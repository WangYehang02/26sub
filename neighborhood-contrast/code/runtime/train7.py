"""CPU flow fitting and velocity probes."""

import numpy as np
import torch
from torch import nn


class Field(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 3, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, d),
        )

    def forward(self, u, t):
        return self.net(
            torch.cat((u, t, torch.cos(t * 3.14159265), torch.sin(t * 3.14159265)), 1)
        )


def fit(x, mask, seed):
    torch.manual_seed(seed)
    pool = x[mask]
    model = Field(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for step in range(800):
        if step == 640:
            optimizer.param_groups[0]["lr"] = 0.0005
        y = pool[torch.randint(len(pool), (1024,))]
        eps = torch.randn_like(y)
        t = torch.rand((len(y), 1))
        pred = model(t * y + (1 - t) * eps, t)
        loss = (pred - (y - eps)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def residuals(model, x):
    def probe(scale, time):
        return x - model(x * scale, x.new_full((len(x), 1), time))

    z = (probe(0.25, 0.25) + probe(0.5, 0.5)) / 2
    # Match the contiguous residual stack used in the experiments. Array
    # order can otherwise alter float32 reductions and near-tied midranks.
    e = np.ascontiguousarray(probe(1.0, 0.5).numpy())
    return z.numpy(), (e**2).mean(1)
