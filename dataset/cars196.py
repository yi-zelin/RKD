import os

from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader

__all__ = ['Cars196Metric']


class Cars196Metric(ImageFolder):
    num_training_classes = 196

    def __init__(self, root, train=False, transform=None, target_transform=None, download=False, **kwargs):
        split = 'train' if train else 'test'
        self.root = os.path.join(root, split)
        self.transform = transform
        self.target_transform = target_transform
        self.loader = default_loader

        ImageFolder.__init__(self, self.root,
                             transform=transform, target_transform=target_transform, **kwargs)
