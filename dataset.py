"""Dataset fixtures, image transforms, stratified splitting and data loaders."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from config import N_CLASSES, WEIGHTS


class SyntheticImages(Dataset):
    """Tiny, balanced offline fixture with a class-dependent colored patch."""

    def __init__(self, train, transform=None):
        rng = np.random.default_rng(900 if train else 901)
        self.targets = np.repeat(np.arange(N_CLASSES), 60 if train else 20).tolist()
        rng.shuffle(self.targets)
        self.images = rng.integers(0, 70, (len(self.targets), 32, 32, 3), dtype=np.uint8)
        for pixels, label in zip(self.images, self.targets):
            top, left = 4 + (label // 5) * 14, 2 + (label % 5) * 5
            pixels[top:top + 7, left:left + 6, label % 3] = 225
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


def data_transforms():
    normalize = WEIGHTS.transforms()
    clean = [transforms.ToTensor(), transforms.Normalize(normalize.mean, normalize.std)]
    augment = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    return transforms.Compose(clean), transforms.Compose(augment + clean)


def shuffled_class_indices(targets, seed):
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    return [rng.permutation(np.flatnonzero(labels == label)) for label in range(N_CLASSES)]


def take_indices(groups, start, count):
    return sorted(int(index) for group in groups for index in group[start:start + count])


def make_loader(dataset, indices, args, device, *, shuffle=False):
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        timeout=60 if args.workers > 0 else 0,
    )
