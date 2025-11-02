import torch.nn as nn
from torchvision.models import (
    resnet18,
    ResNet18_Weights, swin_t, Swin_T_Weights, vit_b_16, ViT_B_16_Weights,
)
from transformers import ViTForImageClassification, SwinForImageClassification, CLIPModel, CLIPVisionModel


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

class CLIPVisionClassifier(nn.Module):
    def __init__(self, pretrained_id: str = "openai/clip-vit-base-patch16", num_classes: int = 2):
        super().__init__()
        self.vision = CLIPVisionModel.from_pretrained(pretrained_id)
        hidden = self.vision.config.hidden_size  # 768 for ViT-B/16
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, pixel_values):
        out = self.vision(pixel_values=pixel_values)
        pooled = out.pooler_output  # (B, hidden_size)
        return self.classifier(pooled)

def make_clip():
    model = CLIPVisionClassifier(pretrained_id="openai/clip-vit-base-patch16", num_classes=2)
    # print(model)
    return model


if __name__ == '__main__':
    make_clip()