"""Controlled CIFAR-10 experiments 4-1 through 4-6. See README.md."""
from dataclasses import asdict
from pathlib import Path

import torch
import torchvision
from torchvision import datasets

from config import EXPERIMENTS, WEIGHTS, make_plan, parse_args
from dataset import SyntheticImages, data_transforms, shuffled_class_indices, take_indices, make_loader
from trainer import train_run, evaluate_test
from utils import write_json
from visualize import plot_results


def main():
    args, selected, n_reserved = parse_args()
    n_val = args.val_eval_per_class or n_reserved
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    plan = make_plan(args.train_per_class, selected)
    clean, augment = data_transforms()
    if args.synthetic:
        def dataset(train, transform):
            return SyntheticImages(train, transform)
    else:
        def dataset(train, transform):
            return datasets.CIFAR10(args.data_root, train=train, transform=transform, download=args.download)

    source = "synthetic" if args.synthetic else "CIFAR-10"
    print(f"Data: {source} | Device: {device} | Configurations: {len(plan)}", flush=True)
    clean_data = dataset(True, clean)
    aug_data = dataset(True, augment) if any(run.augment for run in plan.values()) else None
    groups = shuffled_class_indices(clean_data.targets, args.split_seed)
    val_indices = take_indices(groups, 0, n_val)
    train_indices = {
        count: take_indices(groups, n_reserved, count)
        for count in sorted({run.train_per_class for run in plan.values()})
    }
    val_loader = make_loader(clean_data, val_indices, args, device)

    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        "dataset": source, "device_used": str(device), "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "optimizer": "AdamW", "weight_decay": 1e-4,
        "normalization": "ImageNet IMAGENET1K_V1 mean/std, 32x32",
        "weights": "local file" if args.weights_file else WEIGHTS.name,
        "experiments": {group: EXPERIMENTS[group] for group in selected},
        "runs": [asdict(run) for run in plan.values()],
    })
    write_json(args.out / "split.json", {
        "reserved_validation": take_indices(groups, 0, n_reserved),
        "evaluated_validation": val_indices, "train_by_per_class": train_indices,
    })
    results = {}
    for name, run in plan.items():
        _, results[name] = train_run(
            run, args, device, aug_data if run.augment else clean_data, clean_data,
            train_indices[run.train_per_class], val_loader, log_batches="4-4" in selected,
        )
        write_json(args.out / "summary.json", results)
        if results[name]["status"] == "interrupted":
            break
    plot_results(args.out, args.out / "figures")
    if any(result["status"] == "interrupted" for result in results.values()):
        return 130
    if args.test:
        test_loader = make_loader(dataset(False, clean), None, args, device)
        for name, run in plan.items():
            if results[name]["status"] == "completed":
                evaluate_test(run, results[name], test_loader, args, device)
                write_json(args.out / "summary.json", results)
    print(f"Results: {args.out}", flush=True)
    return int(any(result["status"] != "completed" for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
