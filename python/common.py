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


class Net(nn.Module):
    """A NAFNet-style U-shaped network. `full` and `rest` are (norm kind, clamp) at full image size and below it."""

    def __init__(self, width, down, middle, up, full=("layer", float("inf")), rest=("layer", float("inf"))):
        super().__init__()
        self.cfg = (width, down, middle, up, full, rest)
        blocks = lambda c, n: nn.Sequential(*[Block(c, *(full if c == width else rest)) for _ in range(n)])
        self.first, self.last = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        c = [width << i for i in range(len(down) + 1)]
        self.enc = nn.ModuleList([blocks(c[i], n) for i, n in enumerate(down)])
        self.shrink = nn.ModuleList([nn.Conv2d(c[i], c[i + 1], 2, stride=2) for i in range(len(down))])
        self.middle = blocks(c[-1], middle)
        c.reverse()
        self.grow = nn.ModuleList([nn.Conv2d(c[i], 2 * c[i], 1, bias=False) for i in range(len(up))])
        self.dec = nn.ModuleList([blocks(c[i + 1], n) for i, n in enumerate(up)])

    def forward(self, img):
        h, w = img.shape[2:]
        m = 1 << len(self.enc)
        x = self.first(nn.functional.pad(img, (0, -w % m, 0, -h % m)))
        skips = []
        for e, s in zip(self.enc, self.shrink):
            x = e(x)
            skips.append(x)
            x = s(x)
        x = self.middle(x)
        for g, d in zip(self.grow, self.dec):
            x = d(nn.functional.pixel_shuffle(g(x), 2) + skips.pop())
        return self.last(x)[:, :, :h, :w] + img


def randomise(m):
    """Random norm and residual scales, so that every part of a block changes the answer."""
    with torch.no_grad():
        for b in m.modules():
            if isinstance(b, Block):
                for n in (b.norm1, b.norm2):
                    n.weight.uniform_(0.5, 1.5), n.bias.uniform_(-0.2, 0.2)
                b.beta.uniform_(-1, 1), b.gamma.uniform_(-1, 1)
    return m.eval()


def make(c, h, w, kind="layer", clamp=float("inf"), seed=0):
    torch.manual_seed(seed)
    return randomise(Block(c, kind, clamp)), torch.randn(1, c, h, w)


def make_net(h, w, *cfg, seed=0):
    torch.manual_seed(seed)
    return randomise(Net(*cfg)), torch.rand(1, 3, h, w)


def _block(m):
    parts = [m.norm1, m.conv1, m.conv2, m.sca, m.conv3, m.norm2, m.conv4, m.conv5]
    return [t for p in parts for t in (p.weight, p.bias)] + [m.beta, m.gamma]


def _norm(kind, clamp):
    return struct.pack("<If", int(kind != "layer"), clamp)


def save(path, m, x):
    """Writes the model, the input, and PyTorch's output for it."""
    with torch.inference_mode():
        y = m(x)
    assert y.isfinite().all()
    h, w = x.shape[2:]
    if isinstance(m, Block):
        head, flat = b"SPE1" + struct.pack("<3I", m.c, h, w) + _norm(m.kind, m.clamp), _block(m)
    else:
        width, down, middle, up, full, rest = m.cfg
        head = b"SPN1" + struct.pack("<5I", h, w, width, middle, len(down)) + _norm(*full) + _norm(*rest)
        head += struct.pack(f"<{2 * len(down)}I", *down, *up)
        flat = [m.first.weight, m.first.bias]
        for e, s in zip(m.enc, m.shrink):
            flat += [t for b in e for t in _block(b)] + [s.weight, s.bias]
        flat += [t for b in m.middle for t in _block(b)]
        for g, d in zip(m.grow, m.dec):
            flat += [g.weight] + [t for b in d for t in _block(b)]
        flat += [m.last.weight, m.last.bias]
    with open(path, "wb") as f:
        f.write(head + np.concatenate([t.detach().numpy().ravel() for t in [*flat, x, y]]).astype("<f4").tobytes())


if __name__ == "__main__":  # writes the golden test files
    from pathlib import Path
    out = Path(__file__).parent.parent / "tests/golden"
    for i, a in enumerate([(24, 13, 21), (24, 16, 16, "affine", 8.0), (48, 8, 33, "layer", 1.5), (6, 1, 1), (7, 5, 3),
                           (12, 32, 48)]):
        save(out / f"case{i}.bin", *make(*a, seed=i))
    layer, affine = ("layer", float("inf")), ("affine", 8.0)
    for i, a in enumerate([(32, 48, 4, [1, 1, 1, 1], 1, [1, 1, 1, 1], affine, layer),  # four levels, like the big one
                           (37, 50, 6, [1, 2], 2, [2, 1], layer, ("layer", 1.5)),      # needs padding
                           (3, 1, 5, [1], 1, [1], layer, layer)]):                     # tiny and odd
        save(out / f"net{i}.bin", *make_net(*a, seed=i))
