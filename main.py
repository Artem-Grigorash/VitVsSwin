import torch
import torch.nn as nn

from dataset_preparation import build_splits, make_loaders
from models import make_resnet, make_vit, make_swin
from train_and_eval import train_one_epoch, evaluate

# ----------------------------------------------
# This is the main file with model training
# ----------------------------------------------

EPOCHS = 25
LR = 3e-4
WEIGHT_DECAY = 0.05
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATIENCE = 25
MIN_DELTA = 1e-3


def run_model(model, name, train_loader, val_loader, test_loader):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None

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

    models = [
        ("ResNet18", make_resnet()),
        ("ViT_B_16", make_vit()),
        ("Swin_T", make_swin()),
    ]

    results = {}
    for name, model in models:
        acc = run_model(model, name, train_loader, val_loader, test_loader)
        results[name] = acc

    print("\n=== Final accuracy (test acc) ===")
    for k, v in results.items():
        print(f"{k}: {v:.3f}")
