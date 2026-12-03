"""GRU classifier for static and dynamic Avaaz landmark samples."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


class LandmarkGRU(nn.Module):
    def __init__(self, hidden_size=128, num_layers=1, num_classes=32, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(2 * 21 * 3, hidden_size, num_layers, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, x, mask=None):
        """Return (B, 32) logits. True in mask identifies a real frame."""
        features = x.flatten(start_dim=2)
        if mask is None:
            _, hidden = self.gru(features)
            return self.classifier(hidden[-1])

        if mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be a boolean (B, T) tensor")
        sequences = [frames[valid] for frames, valid in zip(features, mask, strict=True)]
        lengths = [len(sequence) for sequence in sequences]
        if min(lengths) == 0:
            raise ValueError("Every sample must contain at least one real frame")
        packed = pack_padded_sequence(
            pad_sequence(sequences, batch_first=True),
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])
