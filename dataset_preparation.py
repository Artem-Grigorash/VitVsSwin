from functools import partial

import torch
from torch.utils.data import Subset, random_split, DataLoader
from torchvision.datasets import STL10

from transforms import train_tf, eval_tf

# ---------------------------------------------------------------
# This file needs to prepare train, val and test datasets.
# ---------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        print("Using CUDA.")
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("Using Apple MPS.")
        return torch.device("mps")
    print("Using CPU.")
    return torch.device("cpu")

DEVICE = get_device()

def cat_dog_to_binary(y, cat_id):
    return 1 if y == cat_id else 0

# We take only 2 classes: cat and dog and split the dataset into train/val/test
def build_splits():
    base_train = STL10(root="./data", split="train", download=False)
    base_test = STL10(root="./data", split="test", download=False)
    classes = base_train.classes
    cat_id, dog_id = classes.index("cat"), classes.index("dog")

    def keep_idx(ds, keep):
        return [i for i in range(len(ds)) if ds[i][1] in keep]

    train_idx = keep_idx(base_train, (cat_id, dog_id))
    test_idx = keep_idx(base_test, (cat_id, dog_id))
    to01 = partial(cat_dog_to_binary, cat_id=cat_id)
    train_full = STL10(root="./data", split="train", download=False,
                       transform=train_tf, target_transform=to01)
    test_full = STL10(root="./data", split="test", download=False,
                      transform=eval_tf, target_transform=to01)

    train_2cls = Subset(train_full, train_idx)
    test_2cls = Subset(test_full, test_idx)

    g = torch.Generator().manual_seed(42)
    n_train = int(0.8 * len(train_2cls))
    n_val = len(train_2cls) - n_train
    train_set, val_set = random_split(train_2cls, [n_train, n_val], generator=g)

    return train_set, val_set, test_2cls


# Make loaders for train, val and test datasets
def make_loaders(train_set, val_set, test_set):
    pin = (DEVICE == "cuda")
    num_workers = 0
    if DEVICE.type == "cuda" or DEVICE.type == "mps":
        num_workers = 4

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True,
                              num_workers=num_workers, pin_memory=pin, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False,
                            num_workers=num_workers, pin_memory=pin, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False,
                             num_workers=num_workers, pin_memory=pin, persistent_workers=True)
    return train_loader, val_loader, test_loader
