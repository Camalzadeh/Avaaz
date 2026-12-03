"""Small frame-wise CNN baseline for RGB images and videos."""

import torch
from torch import nn

from avaaz.labels import NUM_CLASSES


class _FrameClassifier(nn.Module):
    """Average logits over the valid frames of an image or video batch."""

    def __init__(self, frame_model, num_classes):
        super().__init__()
        self.frame_model = frame_model
        self.num_classes = num_classes

    def forward(self, x, mask=None):
        """Return one ``(B, num_classes)`` logit row per image or video."""
        if x.ndim == 4:
            if mask is not None:
                raise ValueError("mask is only used with video batches shaped (B, T, C, H, W)")
            return self.frame_model(x)
        if x.ndim != 5:
            raise ValueError(f"Expected image (B,C,H,W) or video (B,T,C,H,W), got {tuple(x.shape)}")

        batch_size, frames, channels, height, width = x.shape
        if frames < 1 or channels != 3:
            raise ValueError("Video input must contain at least one three-channel frame")
        if mask is None:
            logits = self.frame_model(x.reshape(batch_size * frames, channels, height, width))
            logits = logits.reshape(batch_size, frames, -1)
            return logits.mean(dim=1)
        if mask.shape != (batch_size, frames):
            raise ValueError(f"mask must have shape {(batch_size, frames)}")
        mask = mask.to(device=x.device, dtype=torch.bool)
        frame_indices = mask.nonzero(as_tuple=False)
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("Every video must have at least one unmasked frame")
        frame_logits = self.frame_model(x[mask])
        pooled = frame_logits.new_zeros((batch_size, self.num_classes)).index_add(
            0, frame_indices[:, 0], frame_logits
        )
        return pooled / mask.sum(dim=1, keepdim=True).to(dtype=frame_logits.dtype)


class SmallCNN(_FrameClassifier):
    """Small CNN backbone for the RGB baseline."""

    def __init__(self, *, num_classes=NUM_CLASSES, dropout=0.2):
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        frame_model = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
        super().__init__(frame_model, num_classes)


class RGBResNet18(_FrameClassifier):
    """Fine-tune an ImageNet ResNet18 for Avaaz's 32 classes."""

    def __init__(self, *, pretrained=True):
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, NUM_CLASSES)
        super().__init__(backbone, NUM_CLASSES)
