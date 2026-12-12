"""Training, validation, checkpoint selection and held-out testing."""
import csv
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, replace

import torch
from torch import nn

from config import BATCH_METRICS, EXPERIMENTS, METRICS
from dataset import make_loader
from models import make_model
from utils import seed_run, write_json, save_checkpoint


class TrainingSteps:
    """Count successful optimizer updates and optionally write Batch Loss rows."""

    def __init__(self, handle):
        self.writer = csv.DictWriter(handle, fieldnames=BATCH_METRICS) if handle else None
        self.count = 0
        self.epoch = 0
        if self.writer:
            self.writer.writeheader()

    def record(self, batch, loss, *, updated):
        self.count += int(updated)
        if self.writer:
            self.writer.writerow(dict(
                epoch=self.epoch, batch=batch, global_step=self.count,
                batch_loss=loss, updated=int(updated),
            ))


def run_epoch(model, loader, criterion, device, optimizer=None, *, steps=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    samples = 0
    record_loss = training and steps is not None and steps.writer is not None
    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            batch_loss = loss.detach().item() if record_loss else None
            finite = math.isfinite(batch_loss) if record_loss else torch.isfinite(loss).item()
            if not finite:
                if record_loss:
                    steps.record(batch, batch_loss, updated=False)
                phase = "training" if training else "evaluation"
                raise FloatingPointError(f"Non-finite loss in {phase} batch {batch}")
            if training:
                loss.backward()
                optimizer.step()
                if steps is not None:
                    steps.record(batch, batch_loss, updated=True)
            totals[0] += loss.detach() * labels.numel()
            totals[1] += (logits.detach().argmax(dim=1) == labels).sum()
            samples += labels.numel()
    loss_sum, correct = totals.tolist()
    return loss_sum / samples, 100.0 * correct / samples


def train_run(run, args, device, train_data, clean_data, indices, val_loader, *, log_batches=False):
    folder = args.out / run.name
    folder.mkdir()
    checkpoint = folder / "best.pt"
    rows, best = [], None
    started = time.perf_counter()
    summary = {
        **asdict(run), "n_train": len(indices),
        "epochs_requested": args.epochs, "status": "completed",
    }
    batch_context = nullcontext()
    if log_batches and run.name in EXPERIMENTS["4-4"]:
        # Preserve finished updates even if the process stops during the epoch.
        batch_context = (folder / "batch_metrics.csv").open(
            "w", buffering=1, newline="", encoding="utf-8"
        )
    with (
        batch_context as batch_handle,
        (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as handle,
    ):
        steps = TrainingSteps(batch_handle)
        writer = csv.DictWriter(handle, fieldnames=METRICS)
        writer.writeheader()
        try:
            seed_run(args.seed)
            model = make_model(run, args.seed, args.weights_file).to(device)
            seed_run(args.seed)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=1e-4)
            train_loader = make_loader(train_data, indices, args, device, shuffle=True)
            clean_loader = make_loader(clean_data, indices, args, device)
            summary.update(
                parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                steps_per_epoch=len(train_loader),
            )
            for epoch in range(1, args.epochs + 1):
                steps.epoch = epoch
                opt_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer, steps=steps)
                train_loss, train_acc = run_epoch(model, clean_loader, criterion, device)
                val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
                row = dict(zip(METRICS, (
                    epoch, steps.count, opt_loss, train_loss, train_acc, val_loss, val_acc
                )))
                if best is None or val_acc > best["val_acc"]:
                    save_checkpoint(checkpoint, model, epoch)
                    best = row
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(
                    f"{run.name:20} {epoch:>3}/{args.epochs} "
                    f"train {train_acc:6.2f}%  val {val_acc:6.2f}%  val loss {val_loss:.4f}",
                    flush=True,
                )
        except (FloatingPointError, KeyboardInterrupt, RuntimeError, OSError, ValueError) as error:
            status = {
                FloatingPointError: "non_finite", KeyboardInterrupt: "interrupted",
            }.get(type(error), "failed")
            location = f"epoch {steps.epoch}" if steps.epoch else "setup"
            message = str(error) or type(error).__name__
            summary.update(status=status, failed_epoch=steps.epoch or None, error=message)
            print(f"{run.name}: {location}: {message}", flush=True)
    summary.update(
        epochs_completed=len(rows), steps_completed=steps.count,
        seconds=round(time.perf_counter() - started, 2),
        best_epoch=best["epoch"] if best else None,
        best_val_acc=best["val_acc"] if best else None,
        best_val_loss=best["val_loss"] if best else None,
        best_train_acc=best["train_acc"] if best else None,
        last_val_acc=rows[-1]["val_acc"] if rows else None,
    )
    write_json(folder / "summary.json", summary)
    return rows, summary


def evaluate_test(run, result, test_loader, args, device):
    # The checkpoint replaces every learned parameter and BatchNorm buffer.
    model = make_model(replace(run, pretrained=False), args.seed)
    checkpoint = torch.load(
        args.out / run.name / "best.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    test_loss, test_acc = run_epoch(model.to(device), test_loader, nn.CrossEntropyLoss(), device)
    result.update(test_loss=test_loss, test_acc=test_acc)
    write_json(args.out / run.name / "summary.json", result)
