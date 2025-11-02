import torch
import torch.nn as nn

from dataset_preparation import build_splits, make_loaders, get_device
from models import make_resnet, make_vit, make_swin, make_clip
from train_and_eval import train_one_epoch, evaluate
from freeze_utils import FreezeStrategy, apply_freeze
from lora_utils import apply_lora

# ----------------------------------------------
# This is the main file with model training
# ----------------------------------------------

EPOCHS = 25
LR = 1e-4
WEIGHT_DECAY = 0.05
SEED = 42
DEVICE = get_device()
PATIENCE = 10
MIN_DELTA = 1e-3


def run_model(model, name, train_loader, val_loader, test_loader):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if DEVICE.type == "cuda" else None

    best_val, best_state = -float("inf"), None
    patience_ctr = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scaler, criterion)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        print(f"[{name}] Epoch {epoch:02d}: "
              f"train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
              f"val_loss={va_loss:.4f} acc={va_acc:.3f}")

        if va_acc > best_val + MIN_DELTA:
            best_val = va_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"[{name}] Early stopping on epoch{epoch} — val_acc does not grow for {PATIENCE} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    te_loss, te_acc = evaluate(model, test_loader, criterion)
    print(f"[{name}] TEST: loss={te_loss:.4f} acc={te_acc:.3f}")
    return te_acc


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_set, val_set, test_set = build_splits()
    train_loader, val_loader, test_loader = make_loaders(train_set, val_set, test_set)

    # Model factories so each strategy starts from a fresh model instance
    models = [
        ("ResNet18", make_resnet),
        ("ViT_B_16", make_vit),
        ("Swin_T", make_swin),
        ("Clip_b_16", make_clip),
    ]

    # Classifier head prefixes for each model to keep trainable when freezing
    cls_prefix = {
        "ResNet18": ("fc",),
        "ViT_B_16": ("heads.head",),
        "Swin_T": ("head",),
        "Clip_b_16": ("classifier",),
    }

    # All freeze strategies to evaluate
    strategies = [
        (FreezeStrategy.NO, False),
        (FreezeStrategy.NO, True),
        (FreezeStrategy.LAST, False),
        (FreezeStrategy.PCT70, False),
    ]

    results = {}
    for name, maker in models:
        for strat, lora in strategies:

            model = maker()
            apply_freeze(model, cls_prefix[name], strat)
            # Only apply LoRA to models compatible with PEFT (skip torchvision ResNet)
            if lora:
                model = apply_lora(model, model_name=name)

            suffix = "+LORA" if lora else ""
            tag = f"{name} [{strat.value}{suffix}]"
            acc = run_model(model, tag, train_loader, val_loader, test_loader)
            results[tag] = acc

    print("\n=== Final accuracy (test acc) ===")
    for k, v in results.items():
        print(f"{k}: {v:.3f}")
