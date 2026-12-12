"""Controlled CIFAR-10 experiments 4-1 through 4-6. See README.md."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights


EXPERIMENTS = {
    "4-1": ("mlp", "cnn"),
    "4-2": ("cnn", "resnet18_random"),
    "4-3": ("resnet18_random", "resnet18_pretrained"),
    "4-4": ("cnn_lr_low", "cnn", "cnn_lr_high"),
    "4-5": ("cnn", "cnn_aug"),
    "4-6": ("cnn_small", "cnn_medium", "cnn"),
}
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
N_CLASSES = 10
METRICS = (
    "epoch", "steps", "train_opt_loss", "train_loss", "train_acc", "val_loss", "val_acc"
)
BATCH_METRICS = ("epoch", "batch", "global_step", "batch_loss", "updated")
DEFAULT_TARGET_ACCURACY = 60.0
DEFAULT_MOVING_AVERAGE_WINDOW = 20


@dataclass(frozen=True)
class Run:
    name: str
    model: str
    train_per_class: int
    lr: float = 1e-3
    augment: bool = False
    pretrained: bool = False


def make_plan(train_per_class, selected):
    n = train_per_class
    candidates = {
        "mlp": Run("mlp", "mlp", n),
        "cnn": Run("cnn", "cnn", n),
        "resnet18_random": Run("resnet18_random", "resnet18", n),
        "resnet18_pretrained": Run("resnet18_pretrained", "resnet18", n, pretrained=True),
        "cnn_lr_low": Run("cnn_lr_low", "cnn", n, lr=1e-4),
        "cnn_lr_high": Run("cnn_lr_high", "cnn", n, lr=1e-2),
        "cnn_aug": Run("cnn_aug", "cnn", n, augment=True),
        "cnn_small": Run("cnn_small", "cnn", n // 5),
        "cnn_medium": Run("cnn_medium", "cnn", n // 2),
    }
    return {name: candidates[name] for name in dict.fromkeys(
        name for group in selected for name in EXPERIMENTS[group]
    )}


def accuracy_percent(value):
    number = float(value)
    if not 0 <= number <= 100:
        raise argparse.ArgumentTypeError("target accuracy must be between 0 and 100")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("moving average window must be positive")
    return number


def add_plot_options(parser):
    parser.add_argument(
        "--target-accuracy", type=accuracy_percent, default=DEFAULT_TARGET_ACCURACY,
        help="Validation accuracy threshold in percent (fallback: 60)",
    )
    parser.add_argument(
        "--moving-average-window", type=positive_int, default=DEFAULT_MOVING_AVERAGE_WINDOW,
        help="Trailing Batch Loss averaging window in updates (fallback: 20)",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", *EXPERIMENTS], default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-eval-per-class", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--weights-file", type=Path, help="Local official ResNet18 ImageNet weights")
    parser.add_argument("--download", action="store_true", help="Allow CIFAR-10 download if missing")
    parser.add_argument("--test", action="store_true", help="Evaluate completed runs on the held-out test set")
    parser.add_argument("--synthetic", action="store_true", help="Use an offline smoke-test fixture")
    add_plot_options(parser)
    args = parser.parse_args()
    selected = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    max_train, max_val = (50, 10) if args.synthetic else (4500, 500)
    min_train = 5 if "4-6" in selected else 1
    if not min_train <= args.train_per_class <= max_train:
        parser.error(f"--train-per-class must be {min_train}..{max_train} for this run")
    if args.val_eval_per_class is not None and not 1 <= args.val_eval_per_class <= max_val:
        parser.error(f"--val-eval-per-class must be 1..{max_val}")
    if min(args.epochs, args.batch_size, args.cpu_threads) < 1 or args.workers < 0:
        parser.error("epochs, batch size and CPU threads must be positive, and workers nonnegative")
    if not all(0 <= seed < 2**32 for seed in (args.seed, args.split_seed)):
        parser.error("seeds must be between 0 and 2**32 - 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA device requested but unavailable")
    if args.out.exists():
        parser.error("--out already exists. Choose a new output directory")
    return args, selected, max_val
