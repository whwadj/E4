"""Render the selected comparisons from saved experiment records."""
import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import (
    DEFAULT_MOVING_AVERAGE_WINDOW, DEFAULT_TARGET_ACCURACY, EXPERIMENTS, METRICS,
    N_CLASSES, add_plot_options,
)

# Insertion order is also the order in the global summary.
LABELS = {
    "mlp": "MLP",
    "cnn": "CNN",
    "resnet18_random": "ResNet18 Random",
    "resnet18_pretrained": "ResNet18 Pretrained",
    "cnn_lr_low": "CNN (LR = 0.0001)",
    "cnn_lr_high": "CNN (LR = 0.01)",
    "cnn_aug": "CNN with Augmentation",
    "cnn_small": "CNN Small Dataset",
    "cnn_medium": "CNN Medium Dataset",
}
COLORS = dict(zip(LABELS, (
    "#a34b92", "#0072b2", "#d55e00", "#008563", "#996600", "#753b87",
    "#a8513f", "#457581", "#63802a",
)))
MARKERS = dict(zip(LABELS, ("s", "o", "^", "D", "v", "P", "X", "<", ">")))
TITLES = {
    "4-1": "MLP and CNN", "4-2": "CNN and Randomly Initialized ResNet18",
    "4-3": "Random and Pretrained ResNet18", "4-4": "Learning Rate Comparison",
    "4-5": "CNN With and Without Data Augmentation", "4-6": "Training Set Size",
}
INK = "#243444"
MISSING = float("nan")
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.edgecolor": "#c8d0d8", "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.axisbelow": True, "grid.color": "#e3e8ee", "grid.linewidth": 0.7,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "lines.linewidth": 1.9, "lines.markersize": 4.5,
}


def number(value, *, minimum=-math.inf, maximum=math.inf):
    if isinstance(value, bool):
        return MISSING
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return MISSING
    return value if math.isfinite(value) and minimum <= value <= maximum else MISSING


def integer(value, minimum=1):
    value = number(value, minimum=minimum)
    return int(value) if value.is_integer() else None


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        print(f"Warning: cannot read {path}: {error}", flush=True)
        return {}
    return data if isinstance(data, dict) else {}


def read_csv(path):
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            yield from csv.DictReader(source)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, csv.Error) as error:
        print(f"Warning: cannot read {path}: {error}", flush=True)


def epoch_rows(path):
    rows = {}
    for record in read_csv(path):
        epoch = integer(record.get("epoch"))
        if epoch is not None:
            rows[epoch] = {
                metric: number(record.get(metric), minimum=0,
                               maximum=100 if metric.endswith("_acc") else math.inf)
                for metric in METRICS if metric != "epoch"
            }
    return [dict(epoch=epoch, **rows[epoch]) for epoch in sorted(rows)]


def best_validation(rows):
    valid = (row for row in rows if math.isfinite(row["val_acc"]))
    return max(valid, key=lambda row: row["val_acc"], default=None)


def best_label(best):
    return f"Best {best['val_acc']:.2f}% (E{best['epoch']})" if best else "No valid validation accuracy"


def run_status(result):
    status = {
        "failed": "Failed", "non_finite": "Non-finite loss", "interrupted": "Interrupted",
        "incomplete": "Incomplete records", "missing": "No run records",
    }.get(str(result.get("status")), "")
    epoch = integer(result.get("failed_epoch"))
    return f"{status} (E{epoch})" if status and epoch else status


def with_status(label, result):
    status = run_status(result)
    return f"{label} · {status}" if status else label


def figure(title, source, *, panels=1, size=None):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, panels, figsize=size or ((12, 5) if panels == 2 else (9, 5)),
            layout="constrained",
        )
        for ax in fig.axes:
            ax.grid(axis="y")
        fig.suptitle(f"{title}\n{source}", fontsize=13, fontweight="semibold")
    return fig, axes


def save_figure(fig, path):
    try:
        fig.savefig(path, dpi=300, facecolor="white")
    finally:
        plt.close(fig)


def footer_legend(fig, handles, columns=3, text=None):
    legend = fig.legend(handles=handles, loc="outside lower center", ncols=columns, fontsize=8,
                        frameon=False, labelcolor=INK, title=text, title_fontsize=8.5)
    legend.get_title().set_color(INK)


def note(fig, text):
    fig.supxlabel(text, fontsize=8.5, color=INK)


def empty(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK)


def epoch_axis(ax, ylabel, *, accuracy=False):
    ax.set(xlabel="Epoch", ylabel=ylabel)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    if accuracy:
        ax.set_ylim(0, 100)


def line_handle(label, color=INK, *, style="-", marker=None):
    return Line2D([], [], color=color, linewidth=1.9, linestyle=style, marker=marker, label=label)


def line(ax, x, y, *, color, style="-", marker=None, alpha=1, width=1.9):
    ax.plot(x, y, color=color, linestyle=style, marker=marker, markersize=4.5,
            linewidth=width, alpha=alpha)


def observed_series(points):
    """Break lines across missing positions without adding any values."""
    x, y = [], []
    for position, value in points:
        if x and position > x[-1] + 1:
            x.append(position - 1)
            y.append(MISSING)
        x.append(position)
        y.append(value)
    return x, y


def mark_best(ax, best, color):
    if best:
        ax.scatter(best["epoch"], best["val_acc"], marker="*", s=116, color=color,
                   edgecolor="white", linewidth=0.7, zorder=5, clip_on=False)


def plot_group(group, names, histories, out, synthetic, results=None):
    results = results or {}
    fig, (loss_ax, acc_ax) = figure(
        f"Experiment {group} · {TITLES[group]}", dataset_label(synthetic), panels=2,
    )
    epoch_axis(loss_ax, "Cross-entropy Loss")
    epoch_axis(acc_ax, "Accuracy (%)", accuracy=True)
    loss_ax.set_title("Cross-entropy Loss")
    acc_ax.set_title("Classification Accuracy")
    handles = []
    for name in names:
        rows = histories.get(name, [])
        color, marker = COLORS[name], MARKERS[name]
        label = LABELS[name]
        if group == "4-4" and name == "cnn":
            label += " (LR = 0.001)"
        for ax, metric in ((loss_ax, "loss"), (acc_ax, "acc")):
            for partition, style in (("train", "--"), ("val", "-")):
                x, y = observed_series((row["epoch"], row[f"{partition}_{metric}"]) for row in rows)
                line(ax, x, y, color=color, style=style, marker=marker)
        best = best_validation(rows)
        mark_best(acc_ax, best, color)
        handles.append(line_handle(
            f"{label} · {with_status(best_label(best), results.get(name, {}))}",
            color, marker=marker,
        ))
    for ax, fields in ((loss_ax, ("train_loss", "val_loss")), (acc_ax, ("train_acc", "val_acc"))):
        if not any(math.isfinite(row[field]) for name in names
                   for row in histories.get(name, []) for field in fields):
            empty(ax, "No valid epoch metrics")
    handles.extend((
        line_handle("Training", style="--"), line_handle("Validation"),
        line_handle("Best validation epoch", style="None", marker="*"),
    ))
    footer_legend(fig, handles, columns=2 if any(len(h.get_label()) > 60 for h in handles) else 3)
    save_figure(fig, out / f"curves_{group}.png")


def plot_convergence(names, histories, results, out, source, target):
    fig, ax = figure("Experiment 4-3 · Validation Convergence", source, size=(10, 5))
    epoch_axis(ax, "Validation Accuracy (%)", accuracy=True)
    ax.axhline(target, color="#697685", linestyle="--", linewidth=1.2)
    handles = []
    for name in names:
        rows = histories[name]
        color, marker = COLORS[name], MARKERS[name]
        x, y = observed_series((row["epoch"], row["val_acc"]) for row in rows)
        line(ax, x, y, color=color, marker=marker)
        best = best_validation(rows)
        first = next((row for row in rows if row["val_acc"] >= target), None)
        mark_best(ax, best, color)
        if first:
            ax.scatter(first["epoch"], first["val_acc"], facecolors="none", edgecolors=color,
                       s=145, linewidth=1.6, zorder=6, clip_on=False)
        reached = f"First reached E{first['epoch']}" if first else "Not reached"
        handles.append(line_handle(
            f"{LABELS[name]}\n{best_label(best)} · {with_status(reached, results[name])}",
            color, marker=marker,
        ))
    handles.append(line_handle(f"Target: {target:g}%", "#697685", style="--"))
    if not any(best_validation(histories[name]) for name in names):
        empty(ax, "No valid validation accuracy")
    footer_legend(fig, handles, text="○ First recorded epoch at target   ·   ★ Best validation epoch")
    save_figure(fig, out / "convergence_4-3.png")


def batch_series(path, window):
    steps, losses, average, invalid = [], [], [], []
    trailing = deque(maxlen=window)
    last_step = None
    for row in read_csv(path):
        step = integer(row.get("global_step"), minimum=0)
        loss = number(row.get("batch_loss"), minimum=0)
        if step is None:
            continue
        if row.get("updated") == "0" or step == 0 or not math.isfinite(loss):
            invalid.append(step)
            trailing.clear()
            last_step = None
            steps.append(step)
            losses.append(MISSING)
            average.append(MISSING)
            continue
        if last_step is not None and step <= last_step:
            continue
        if last_step is not None and step > last_step + 1:
            trailing.clear()
            steps.append(step - 1)
            losses.append(MISSING)
            average.append(MISSING)
        trailing.append(loss)
        steps.append(step)
        losses.append(loss)
        average.append(sum(value / len(trailing) for value in trailing))
        last_step = step
    return steps, losses, average, invalid


def plot_optimization(names, results, records, out, source, window):
    fig, ax = figure("Experiment 4-4 · Optimization Stability", source, size=(11, 5))
    ax.set(xlabel="Optimization Step", ylabel="Batch Loss")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    handles, has_loss = [], False
    for index, name in enumerate(names):
        path = records / name / "batch_metrics.csv"
        x, raw, avg, invalid = batch_series(path, window)
        valid = any(math.isfinite(loss) for loss in raw)
        has_loss |= valid
        color, marker = COLORS[name], MARKERS[name]
        line(ax, x, raw, color=color, alpha=0.26, width=1.05,
             marker=marker if len(x) < 30 else None)
        line(ax, x, avg, color=color, marker=marker if len(x) < 30 else None)
        if invalid:
            ax.scatter(invalid, [0.04 + index * 0.055] * len(invalid), marker="x", s=45,
                       color=color, transform=ax.get_xaxis_transform(), zorder=5)
        lr = number(results[name].get("lr"), minimum=0)
        label = f"LR = {lr:g}" if math.isfinite(lr) else LABELS[name]
        if invalid:
            label += " · Invalid Batch Loss (×)"
        if not valid:
            message = "No valid Batch Loss" if path.is_file() else "Batch Loss log missing"
            print(f"Warning: {name}: {message} ({path})", flush=True)
            label += f" · {message}"
        handles.append(line_handle(with_status(label, results[name]), color, marker=marker))
    if not has_loss:
        empty(ax, "No valid Batch Loss records")
    footer_legend(
        fig, handles, columns=1 if any(len(h.get_label()) > 48 for h in handles) else 3,
        text=f"Faint: recorded Batch Loss   ·   Dark: trailing mean over up to {window} updates"
             "   ·   ×: invalid record at the recorded step",
    )
    save_figure(fig, out / "optimization_4-4.png")


def paired_accuracy(row):
    return math.isfinite(row["train_acc"]) and math.isfinite(row["val_acc"])


def gap(row):
    return row["train_acc"] - row["val_acc"]


def gap_axis(ax):
    ax.set_ylabel("Generalization Gap (pp)")
    ax.axhline(0, color="#8693a1", linewidth=0.9)
    ax.margins(y=0.22)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))


def finish_gap_axis(ax):
    low, high = ax.get_ylim()
    if high - low < 2:
        ax.set_ylim(-1, 1)


def bar_value(ax, x, y, *, inside=False):
    offset = -4 if inside else (4 if y >= 0 else -4)
    ax.annotate(f"{y:.2f}", (x, y), xytext=(0, offset), textcoords="offset points",
                ha="center", va="bottom" if offset > 0 else "top", fontsize=8,
                color="white" if inside else INK)


def plot_generalization(names, histories, results, out, source):
    fig, (gap_ax, acc_ax) = figure("Experiment 4-5 · Generalization and Overfitting", source, panels=2)
    epoch_axis(gap_ax, "Generalization Gap (pp)")
    gap_axis(gap_ax)
    gap_ax.set_title("Training Minus Validation Accuracy")
    acc_ax.set(title="Final Recorded Epoch", ylabel="Accuracy (%)", ylim=(0, 100), xlim=(-0.55, 1.55))
    labels, final_epochs, handles = [], [], []
    for index, (name, label) in enumerate(zip(names, ("Without Augmentation", "With Augmentation"))):
        rows, color = histories[name], COLORS[name]
        x, y = observed_series((row["epoch"], gap(row)) for row in rows)
        line(gap_ax, x, y, color=color, marker=MARKERS[name])
        handles.append(line_handle(with_status(label, results[name]), color, marker=MARKERS[name]))
        final = rows[-1] if rows else None
        if final is None or not paired_accuracy(final):
            labels.append(f"{label}\nEpoch {final['epoch']}" if final else label)
            acc_ax.text(index, 12, "No valid pair", ha="center", fontsize=9)
            continue
        epoch = final["epoch"]
        final_epochs.append(epoch)
        labels.append(f"{label}\nEpoch {epoch}")
        for partition, offset, hatch in (("train", -0.18, "///"), ("val", 0.18, None)):
            value = final[f"{partition}_acc"]
            acc_ax.bar(index + offset, value, width=0.32, color=color, hatch=hatch,
                       edgecolor="white", linewidth=0.6)
            bar_value(acc_ax, index + offset, value, inside=value >= 91)
    acc_ax.set_xticks(range(len(labels)), labels)
    if not final_epochs:
        empty(gap_ax, "No valid training and validation accuracy pairs")
    handles += [Patch(facecolor="#53687a", edgecolor="white", hatch="///", label="Train Accuracy"),
                Patch(facecolor="#53687a", label="Validation Accuracy")]
    finish_gap_axis(gap_ax)
    footer_legend(fig, handles, columns=2, text=(
        "Final recorded epochs differ. The bar pairs have different training budgets."
        if len(set(final_epochs)) > 1 else None
    ))
    save_figure(fig, out / "generalization_4-5.png")


def plot_data_scale(names, histories, results, out, source):
    fig, (acc_ax, gap_ax) = figure("Experiment 4-6 · Data Scale and Performance", source, panels=2)
    acc_ax.set(title="Accuracy at a Common Epoch", ylabel="Accuracy (%)", ylim=(0, 100))
    gap_ax.set_title("Training Minus Validation Accuracy")
    gap_axis(gap_ax)
    available, unavailable = [], []
    for name in names:
        count = integer(results[name].get("n_train"))
        valid = {row["epoch"]: row for row in histories[name] if paired_accuracy(row)}
        if count is not None and valid:
            available.append((count, name, valid))
        else:
            reason = "No sample count" if count is None else "No valid metric pair"
            unavailable.append(f"{LABELS[name]}: {with_status(reason, results[name])}")
    common = set.intersection(*(set(rows) for _, _, rows in available)) if available else set()
    for ax in (acc_ax, gap_ax):
        ax.set_xlabel("Number of Training Samples")
    if not common:
        for ax in (acc_ax, gap_ax):
            empty(ax, "No common epoch with valid accuracy pairs")
        if unavailable:
            note(fig, "\n".join(unavailable))
        save_figure(fig, out / "data_scale_4-6.png")
        return

    epoch = max(common)
    selected = [(count, name, rows[epoch]) for count, name, rows in sorted(available)]
    counts = [count for count, _, _ in selected]
    spacing = min((b - a for a, b in zip(counts, counts[1:]) if b > a), default=counts[0] * 0.3)
    for ax in (acc_ax, gap_ax):
        ax.set_xticks(counts, [f"{count:,}" for count in counts])
        margin = max(spacing * 0.55, (counts[-1] - counts[0]) * 0.11)
        ax.set_xlim(counts[0] - margin, counts[-1] + margin)

    for partition, style in (("train", "--"), ("val", "-")):
        values = [row[f"{partition}_acc"] for _, _, row in selected]
        line(acc_ax, counts, values, color=INK, style=style)
    updates = []
    for count, name, row in selected:
        color, marker = COLORS[name], MARKERS[name]
        train, val = row["train_acc"], row["val_acc"]
        for value, filled in ((train, False), (val, True)):
            acc_ax.scatter(count, value, marker=marker, s=29 if filled else 57,
                           facecolors=color if filled else "white",
                           edgecolors=color, linewidth=1.25, zorder=4, clip_on=False)
        if abs(train - val) < 7:
            # Give neighboring labels separate baselines and keep them inside the accuracy axis.
            center = max(9, min(91, (train + val) / 2))
            for offset, value in ((9, max(train, val)), (-9, min(train, val))):
                acc_ax.annotate(f"{value:.2f}", (count, center), xytext=(0, offset),
                                textcoords="offset points", ha="center", va="center", fontsize=8)
        else:
            for value in (train, val):
                offset = -6 if value >= 94 else 6
                acc_ax.annotate(f"{value:.2f}", (count, value), xytext=(0, offset),
                                textcoords="offset points", ha="center",
                                va="top" if offset < 0 else "bottom", fontsize=8)
        difference = gap(row)
        gap_ax.bar(count, difference, width=spacing * 0.40, color=color)
        bar_value(gap_ax, count, difference)
        steps = integer(row["steps"], minimum=0)
        step_label = f"{steps:,} updates" if steps is not None else "Update count unavailable"
        updates.append(f"{count:,}: {with_status(step_label, results[name])}")
    finish_gap_axis(gap_ax)
    description = f"Common epoch {epoch} · " + "   |   ".join(updates)
    if unavailable:
        description += "\n" + "   |   ".join(unavailable)
    footer_legend(fig, [
        line_handle("Train Accuracy", style="--"), line_handle("Validation Accuracy"),
    ], columns=2, text=description)
    save_figure(fig, out / "data_scale_4-6.png")


def plot_summary(results, out, source):
    names = [name for name in LABELS if name in results]
    fig, ax = figure("Best Validation Accuracy by Configuration", source,
                     size=(10, max(3, 1.7 + 0.45 * len(names))))
    ax.set(xlabel="Best Validation Accuracy (%)", xlim=(0, 100))
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x")
    if not names:
        ax.set_yticks([])
        empty(ax, "No recorded configurations")
    else:
        ax.set_yticks(range(len(names)), [LABELS[name] for name in names])
        ax.set_ylim(len(names) - 0.5, -0.5)
    for index, name in enumerate(names):
        result = results[name]
        if name == "cnn":
            ax.axhspan(index - 0.48, index + 0.48, color="#eaf4fa", zorder=0)
            ax.get_yticklabels()[index].set_fontweight("bold")
        accuracy = number(result.get("best_val_acc"), minimum=0, maximum=100)
        epoch = integer(result.get("best_epoch"))
        status = run_status(result)
        if not math.isfinite(accuracy) or epoch is None:
            ax.text(1.2, index, with_status("No valid result", result), va="center", fontsize=8.5)
            continue
        ax.barh(index, accuracy, height=0.60, color=COLORS[name])
        label = with_status(f"{accuracy:.2f}% (E{epoch})", result)
        # Move long labels inside the bar when space on the right is limited.
        inside = accuracy > (57 if status else 82)
        ax.annotate(label, (accuracy, index), xytext=(-5 if inside else 5, 0),
                    textcoords="offset points", ha="right" if inside else "left",
                    va="center", color="white" if inside else INK, fontsize=8.5)
    save_figure(fig, out / "summary_accuracy.png")


def dataset_label(synthetic):
    if synthetic is None:
        return "Recorded Experiment Results"
    return "Synthetic smoke test" if synthetic else "CIFAR-10"


def plot_results(records, out, *, target=None, window=None):
    """Render recorded runs into a new figures directory."""
    config = read_json(records / "config.json")
    settings = config.get("args")
    settings = settings if isinstance(settings, dict) else {}
    manifest = config.get("runs")
    planned_runs = {
        entry.get("name"): entry for entry in manifest
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    } if isinstance(manifest, list) else {}
    synthetic = {"synthetic": True, "CIFAR-10": False}.get(str(config.get("dataset")))
    if synthetic is None and isinstance(settings.get("synthetic"), bool):
        synthetic = settings["synthetic"]
    source = dataset_label(synthetic)
    if target is None:
        target = number(settings.get("target_accuracy", DEFAULT_TARGET_ACCURACY), minimum=0, maximum=100)
        if not math.isfinite(target):
            target = DEFAULT_TARGET_ACCURACY
    if window is None:
        window = integer(settings.get("moving_average_window")) or DEFAULT_MOVING_AVERAGE_WINDOW
    global_summary = read_json(records / "summary.json")
    histories, all_results, observed = {}, {}, {}
    for name in LABELS:
        folder = records / name
        entry = global_summary.get(name)
        actual = dict(entry) if isinstance(entry, dict) else {}
        actual.update(read_json(folder / "summary.json"))
        rows = epoch_rows(folder / "metrics.csv")
        result = {**planned_runs.get(name, {}), **actual}
        samples_per_class = integer(result.get("train_per_class"))
        if integer(result.get("n_train")) is None and samples_per_class:
            result["n_train"] = samples_per_class * N_CLASSES
        expected = integer(result.get("epochs_requested")) or integer(settings.get("epochs"))
        if folder.is_dir() or name in global_summary:
            if expected and len(rows) < expected and result.get("status") in (None, "completed"):
                result["status"] = "incomplete"
            observed[name] = result
        else:
            result["status"] = "missing"
        histories[name], all_results[name] = rows, result
    groups = config.get("experiments")
    if isinstance(groups, dict):
        selected = [group for group in EXPERIMENTS if group in groups]
    else:
        selected = [group for group, names in EXPERIMENTS.items() if set(names) <= observed.keys()]
    out.mkdir(parents=True, exist_ok=False)
    for group in selected:
        names = EXPERIMENTS[group]
        plot_group(group, names, histories, out, synthetic, all_results)
        if group == "4-3":
            plot_convergence(names, histories, all_results, out, source, target)
        elif group == "4-4":
            plot_optimization(names, all_results, records, out, source, window)
        elif group == "4-5":
            plot_generalization(names, histories, all_results, out, source)
        elif group == "4-6":
            plot_data_scale(names, histories, all_results, out, source)
    plot_summary(observed, out, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Existing experiment directory")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    add_plot_options(parser)
    parser.set_defaults(target_accuracy=None, moving_average_window=None)
    args = parser.parse_args()
    if not args.results.is_dir():
        parser.error("--results must be an existing directory")
    if args.out.exists():
        parser.error("--out already exists. Choose a new output directory")
    args.out.mkdir(parents=True, exist_ok=False)
    plot_results(args.results, args.out / "figures",
                 target=args.target_accuracy, window=args.moving_average_window)


if __name__ == "__main__":
    main()
