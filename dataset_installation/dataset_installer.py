from torchvision.datasets import STL10

# ------------------------------------------------------------
# This file needs to load the STL10 dataset.
# You should run it only once if everything works fine.
# ------------------------------------------------------------

DATA_ROOT = "../data"

train_ds = STL10(root=DATA_ROOT, split="train", download=True)
test_ds = STL10(root=DATA_ROOT, split="test", download=True)

print("Train size:", len(train_ds))
print("Test size:", len(test_ds))
print("Classes:", train_ds.classes)
