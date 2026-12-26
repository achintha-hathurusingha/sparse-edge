"""The same block in PyTorch, with random weights, plus the case-file writer that the Rust code reads."""
import struct
import numpy as np
import torch
from torch import nn


class Norm(nn.Module):
    def __init__(self, c, kind, clamp):
        super().__init__()
        self.kind, self.clamp = kind, clamp
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x):
        if self.kind == "layer":
            mu = x.mean(1, keepdim=True)
            x = (x - mu) / torch.sqrt((x - mu).pow(2).mean(1, keepdim=True) + 1e-6)
        x = x * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return x if self.clamp == float("inf") else x.clamp(-self.clamp, self.clamp)


class Block(nn.Module):
    def __init__(self, c, kind="layer", clamp=float("inf")):
        super().__init__()
        self.c, self.kind, self.clamp = c, kind, clamp
        self.norm1, self.conv1 = Norm(c, kind, clamp), nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.sca, self.conv3 = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.norm2, self.conv4, self.conv5 = Norm(c, kind, clamp), nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta, self.gamma = nn.Parameter(torch.ones(1, c, 1, 1)), nn.Parameter(torch.ones(1, c, 1, 1))

    def forward(self, x):
        a, b = self.conv2(self.conv1(self.norm1(x))).chunk(2, 1)
        a = a * b
        y = x + self.conv3(a * self.sca(nn.functional.adaptive_avg_pool2d(a, 1))) * self.beta
        a, b = self.conv4(self.norm2(y)).chunk(2, 1)
        return y + self.conv5(a * b) * self.gamma


def make(c, h, w, kind="layer", clamp=float("inf"), seed=0):
    torch.manual_seed(seed)
    m = Block(c, kind, clamp).eval()
    with torch.no_grad():
        for n in (m.norm1, m.norm2):
            n.weight.uniform_(0.5, 1.5), n.bias.uniform_(-0.2, 0.2)
        m.beta.uniform_(-1, 1), m.gamma.uniform_(-1, 1)
    return m, torch.randn(1, c, h, w)


def save(path, m, x):
    with torch.inference_mode():
        y = m(x)
    parts = [m.norm1, m.conv1, m.conv2, m.sca, m.conv3, m.norm2, m.conv4, m.conv5]
    flat = [t.detach().numpy().ravel() for p in parts for t in (p.weight, p.bias)]
    flat += [t.detach().numpy().ravel() for t in (m.beta, m.gamma, x, y)]
    with open(path, "wb") as f:
        f.write(b"SPE1" + struct.pack("<4If", m.c, *x.shape[2:], int(m.kind != "layer"), m.clamp))
        f.write(np.concatenate(flat).astype("<f4").tobytes())


if __name__ == "__main__":  # writes the golden test files
    from pathlib import Path
    out = Path(__file__).parent.parent / "tests/golden"
    for i, a in enumerate([(24, 13, 21), (24, 16, 16, "affine", 8.0), (48, 8, 33, "layer", 1.5), (6, 1, 1), (7, 5, 3),
                           (12, 32, 48)]):
        save(out / f"case{i}.bin", *make(*a, seed=i))
