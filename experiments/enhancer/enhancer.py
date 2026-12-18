#!/usr/bin/env python
"""Zero-DCE-style curve estimator (DCE-Net) trained through the frozen AnthropEco-Net.

7 conv layers (3x3, 32 ch, ReLU), symmetric skip concatenations (conv5 <- [x3,x4], conv6 <- [x2,x5],
conv7 <- [x1,x6]) as in Zero-DCE; conv7 outputs n=8 RGB curve-parameter maps alpha = tanh(.) in [-1, 1];
LE(x) = x + alpha * x * (1 - x), applied 8 times. conv7 is zero-initialised, so alpha = 0 and the
enhancer starts as the exact identity (= no conditioning). Runs at the input's native resolution.

Also wraps the official pretrained Zero-DCE (third_party/Zero-DCE/, Li-Chongyi/Zero-DCE @ e0f4adc) with its
own model.py and test-time preprocessing (RGB/255, no resizing; output = enhance_image).

    python enhancer.py latency       # params + latency per 1024^2 image (GPU if present, and CPU)
"""
import importlib.util
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ZERODCE = HERE.parents[1] / "third_party" / "Zero-DCE"   # fetched by scripts/00_fetch_third_party.sh
N_ITER = 8


class DCENet(nn.Module):
    def __init__(self, nf=32, n_iter=N_ITER):
        super().__init__()
        self.n_iter = n_iter
        self.c1 = nn.Conv2d(3, nf, 3, 1, 1)
        self.c2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.c3 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.c4 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.c5 = nn.Conv2d(2 * nf, nf, 3, 1, 1)
        self.c6 = nn.Conv2d(2 * nf, nf, 3, 1, 1)
        self.c7 = nn.Conv2d(2 * nf, 3 * n_iter, 3, 1, 1)
        nn.init.zeros_(self.c7.weight)               # identity initialisation: alpha = tanh(0) = 0
        nn.init.zeros_(self.c7.bias)

    def forward(self, x):
        """x in [0,1], NCHW. Returns (enhanced, alpha (N, 3*n_iter, H, W))."""
        x1 = F.relu(self.c1(x))
        x2 = F.relu(self.c2(x1))
        x3 = F.relu(self.c3(x2))
        x4 = F.relu(self.c4(x3))
        x5 = F.relu(self.c5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.c6(torch.cat([x2, x5], 1)))
        alpha = torch.tanh(self.c7(torch.cat([x1, x6], 1)))
        y = x
        for a in torch.split(alpha, 3, dim=1):
            y = y + a * y * (1 - y)
        return y, alpha


def tv_loss(alpha):
    """Zero-DCE illumination-smoothness (TV) loss on the curve maps: mean squared horizontal and
    vertical differences, summed over the two directions."""
    dh = (alpha[:, :, 1:, :] - alpha[:, :, :-1, :]).pow(2).mean()
    dw = (alpha[:, :, :, 1:] - alpha[:, :, :, :-1]).pow(2).mean()
    return dh + dw


class ZeroDCEOfficial(nn.Module):
    """Official pretrained Zero-DCE (perceptual), same call signature as DCENet."""

    def __init__(self):
        super().__init__()
        spec = importlib.util.spec_from_file_location("zerodce_model", ZERODCE / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.enhance_net_nopool()
        self.net.load_state_dict(torch.load(ZERODCE / "Epoch99.pth", map_location="cpu"),
                                 strict=True)
        self.net.eval()

    def forward(self, x):
        _, enhanced, r = self.net(x)
        return enhanced, r


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def latency(model, device, size=1024, warm=5, n=20):
    model = model.to(device).eval()
    x = torch.rand(1, 3, size, size, device=device)
    for _ in range(warm):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = torch.tensor(ts)
    return float(ts.mean()), float(ts.std())


def main():
    if sys.argv[1:] == ["latency"]:
        import json
        torch.manual_seed(0)
        m = DCENet()
        x = torch.rand(1, 3, 64, 64)
        assert torch.equal(m(x)[0], x), "identity initialisation failed"
        res = {"params_dcenet": n_params(m), "params_zerodce_official": n_params(ZeroDCEOfficial()),
               "identity_at_init": True, "cpu_threads": torch.get_num_threads()}
        if torch.cuda.is_available():
            res["gpu"] = torch.cuda.get_device_name(0)
            res["gpu_ms_1024"] = latency(m, "cuda")
        res["cpu_ms_1024"] = latency(m, "cpu", n=10)
        print(json.dumps(res, indent=2))
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "enhancer_size_latency.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
