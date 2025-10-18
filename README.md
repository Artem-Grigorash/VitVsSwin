# VitVsSwin — binary cats vs dogs on STL10 with ResNet18, ViT-B/16 and Swin-T

This repository compares three popular image classification backbones — ResNet18, Vision Transformer (ViT-B/16), and Swin Transformer (Swin-T) — on a simple binary task: classify cats vs dogs using the STL10 dataset. All models are initialized with ImageNet-1K pretrained weights and fine-tuned on the two-class subset.

The code is intentionally compact and uniform across models: identical transforms, loader settings, optimizer, and loss are used to focus on architectural differences.


## Features
- STL10 dataset, reduced to cats vs dogs only (labels remapped to {dog:0, cat:1}).
- Three backbones with ImageNet-1K pretrained weights: `resnet18`, `vit_b_16`, `swin_t`.
- Uniform data pipeline and training loop to enable fairer comparison.
- Mixed precision (AMP) automatically enabled on CUDA; MPS and CPU supported.
- Reproducible training (fixed seeds, deterministic cuDNN settings).


## Repository structure
```
VitVsSwin/
├─ data/                              # STL10 files (downloaded via torchvision or provided here)
│  └─ stl10_binary/...                # Binary tar and extracted dataset structure
├─ dataset_installation/
│  ├─ dataset_installer.py            # One-time download helper for STL10 (train/test)
│  └─ check.py                        # Quick sanity check (count, classes, sample image)
├─ dataset_preparation.py             # Dataset splits (train/val/test) and DataLoaders
├─ transforms.py                      # Train/eval torchvision transforms (IMG_SIZE=224)
├─ models.py                          # Model factories: ResNet18 / ViT-B/16 / Swin-T (2-class heads)
├─ train_and_eval.py                  # Training and evaluation loops (AMP on CUDA)
├─ main.py                            # End-to-end run: trains all 3 models, reports test acc
├─ res.txt                            # Example logs and final results from one run
├─ REPORT.md                          # Description of the repository author's experimental runs
└─ README.md
```


## Dataset
We use the STL10 dataset from `torchvision.datasets`. You can either:

- Use the included `data/` folder (if already present), or
- Download automatically by running the helper once:
```
python dataset_installation/dataset_installer.py
```
This downloads into `dataset_installation/DATA_ROOT` (configured as `../data` in the script), i.e., the repo-level `data/` directory.

Optional: run a quick check to visualize a sample and verify shapes/classes:
```
python dataset_installation/check.py
```

The training code operates on a 2-class subset (cats and dogs) built from the STL10 train/test splits.


## How it works
- Data preparation: see `dataset_preparation.py`
  - Uses `STL10(root="./data", split="train|test", download=False)`.
  - Filters examples to only two classes: `cat` and `dog`.
  - Remaps labels to `1` for cat and `0` for dog.
  - Splits the two-class training subset into train/val with an 80/20 ratio and a fixed seed.
  - Builds `DataLoader`s with `batch_size=64`, `pin_memory=True` on CUDA, `num_workers=4` on CUDA and `0` otherwise.
- Transforms: see `transforms.py`
  - Train: resize -> random resized crop to 224 -> random horizontal flip -> normalize (ImageNet stats).
  - Eval: resize -> center crop to 224 -> normalize.
- Models: see `models.py`
  - `make_resnet()`, `make_vit()`, `make_swin()` create backbones with ImageNet-1K weights and replace the head with a 2-unit `Linear` layer.
- Training/Eval: see `train_and_eval.py`
  - Uses AdamW, cross-entropy loss, AMP on CUDA; evaluates accuracy and average loss.
- Orchestration: see `main.py`
  - Sets seeds and deterministic flags.
  - Trains each model for a few epochs and reports the best-validation checkpoint’s test accuracy.


## Usage
Run the end-to-end script:
```
python main.py
```
Key training constants (edit `main.py` if needed):
- `EPOCHS = 5`
- `LR = 3e-4`
- `WEIGHT_DECAY = 0.05`
- `SEED = 42`
- `DEVICE` is chosen automatically: CUDA if available, else Apple `mps`, else CPU.

Data/loader settings (edit `dataset_preparation.py` if needed):
- `BATCH_SIZE = 64` (loaders currently use explicit `batch_size=64` literals)
- `NUM_WORKERS = 4` on CUDA, `0` otherwise (set via `make_loaders`).
- Dataset root is `./data` from the project root.

Transform settings (edit `transforms.py` if needed):
- `IMG_SIZE = 224`
- Normalization mean/std = ImageNet statistics.

Model heads are already configured for binary classification.
