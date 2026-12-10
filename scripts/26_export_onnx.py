"""ONNX inference adapter for the browser demo."""

from torch import nn


class _BrowserGRU(nn.Module):
    """Use the dense GRU path after selecting the valid frames in batch size one."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, mask):
        valid_frames = x[:, mask[0]]
        return self.model(valid_frames).softmax(dim=1)
