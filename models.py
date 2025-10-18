import torch.nn as nn
from torchvision.models import (
    resnet18,
    vit_b_16,
    swin_t,
    ResNet18_Weights,
    ViT_B_16_Weights,
    Swin_T_Weights,
)


# -----------------------------------------------------------------------------
# This file needs to create models.
# We take ready-made models and replace the head with a layer with two outputs
# to train for the binary classification task.
# -----------------------------------------------------------------------------

def make_resnet():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def make_vit():
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    in_f = model.heads.head.in_features
    model.heads.head = nn.Linear(in_f, 2)
    return model


def make_swin():
    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    in_f = model.head.in_features
    model.head = nn.Linear(in_f, 2)
    return model
