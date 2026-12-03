"""Static landmark baseline for Azerbaijani fingerspelling."""

import math

from torch import nn

from avaaz.labels import NUM_CLASSES


STATIC_INPUT_SHAPE = (1, 2, 21, 3)
STATIC_INPUT_SIZE = math.prod(STATIC_INPUT_SHAPE)


class StaticMLP(nn.Module):
    """A one-frame MLP that returns logits for the shared 32-letter alphabet."""

    def __init__(self, *, dropout=0.2):
        super().__init__()
        if not isinstance(dropout, (int, float)) or not math.isfinite(dropout):
            raise ValueError("dropout must be a finite number")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(STATIC_INPUT_SIZE, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x, mask=None):
        """Return unnormalized logits for a batch of single-frame landmarks."""
        if x.ndim != 5 or tuple(x.shape[1:]) != STATIC_INPUT_SHAPE:
            raise ValueError(
                "StaticMLP expects input shaped (B, 1, 2, 21, 3); "
                f"got {tuple(x.shape)}"
            )
        return self.classifier(x)
