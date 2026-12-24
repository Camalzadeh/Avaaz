import sys
import time

import torch
from torch import nn

sys.path.insert(0, sys.argv[1])
from avaaz.models.landmark_gru import LandmarkGRU

class LmTransformer(nn.Module):
    def __init__(self, input_size=126, d=64, heads=4, layers=2, max_len=64, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(input_size, d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 32))

    def forward(self, x):
        features = x.flatten(start_dim=2)
        hidden = self.enc(self.inp(features) + self.pos[:, :features.shape[1]])
        return self.head(hidden.mean(1))

torch.set_num_threads(1)
models = {"transformer": LmTransformer(),
          "gru": LandmarkGRU(128, 1),
          "gru_big": LandmarkGRU(256, 2)}
x = torch.randn(1, 32, 2, 21, 3)
for name, model in models.items():
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        for _ in range(20):
            model(x)
        times = []
        for _ in range(200):
            t = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t)
    times.sort()
    print(name, params, f"{params * 4 / 1e6:.2f} MB", f"{times[len(times) // 2] * 1000:.2f} ms")
