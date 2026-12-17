"""Model helpers shared by training (train_transfer.py) and inference
(predict_num.py, gradio_app.py).

IMPORTANT: this file must NOT import pross_data. Importing the dataset loads the
60k Kaggle CSV files, which the demo app should never need.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from train import DEVICE

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def preprocess_for_resnet(x):
    # x: (B, 1, 28, 28) in [0, 1] on DEVICE -> (B, 3, 224, 224) ImageNet normalized
    x = x.repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def build_resnet18(num_classes=10, pretrained=True):
    """pretrained=True  -> ImageNet weights (used for training / fine-tuning).
    pretrained=False -> random init; use it when a checkpoint will be loaded
                        anyway, so inference needs no internet download."""
    weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)
