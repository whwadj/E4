"""Model factory for MLP, CNN and ResNet18."""
import torch
from torch import nn
from torchvision.models import resnet18

from config import N_CLASSES, WEIGHTS


def make_model(run, seed, weights_file=None):
    if run.model == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 32 * 32, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, N_CLASSES),
        )
    if run.model == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128),
            nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, N_CLASSES),
        )
    model = resnet18(weights=None)
    if run.pretrained:
        state = (
            torch.load(weights_file, map_location="cpu", weights_only=True)
            if weights_file else WEIGHTS.get_state_dict(progress=True, check_hash=True)
        )
        model.load_state_dict(state, strict=True)
    # Keep the pretrained conv1 and its stride. Prevent an early 16 -> 8 downsample.
    model.maxpool = nn.Identity()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    return model
