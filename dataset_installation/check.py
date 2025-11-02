from torchvision.datasets import STL10
from torchvision import transforms
from torch.utils import data
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------
# This file needs to check that the STL10 dataset is loaded correctly.
# ---------- Expect parameters ----------
# Number of images: 5000
# Classes: ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
# Image shape: torch.Size([3, 96, 96])
# ----------------------------------------------------------------------------------------------

dataset: data.Dataset = STL10(
    root="../data",
    split="train",
    download=False,
    transform=transforms.ToTensor()
)

print("Number of images:", len(dataset))
print("Classes:", dataset.classes)

# Take one image
image, label = dataset[0]
print("Image shape:", image.shape)
print("Label (number):", label)
print("Class name:", dataset.classes[label])

# Show the image
plt.imshow(image.permute(1, 2, 0))
plt.title(dataset.classes[label])
plt.axis("off")
plt.show()
