"""Shared code for the task-trained enhancer experiment (journal/experiments/enhancer).

Evaluation protocol = journal/evaluate.py via ../sweep/sweep_lib.py (unchanged): Block B input
resized to 1024 (albumentations Resize = cv2 linear) + ImageNet norm, no TTA; GT resized to 1024
(nearest), RAW_TO_DAMAGE / RAW_TO_MACRO LUTs, IoUMeter, mIoU from summed confusion matrices.
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parents[1]
SWEEP = JOURNAL / "experiments" / "sweep"
sys.path.insert(0, str(SWEEP))
import sweep_lib as sl  # noqa: E402  (puts journal/ and AnthopecoNet/ on sys.path)
from sweep_lib import pl  # noqa: E402
from anthropeco_train import (AnthropecoNet, MTLLoss, build_lut, _resize, IoUMeter,  # noqa: E402
                              RAW_TO_DAMAGE, RAW_TO_MACRO, N_DAMAGE, N_MACRO, IMAGENET_MEAN, IMAGENET_STD)

RESULTS = HERE / "results"
LOGS = HERE / "logs"
CACHE = HERE / "cache"
EVAL_SIZE = pl.EVAL_SIZE                     # 1024
SEED = 0
# Head-A class weights the checkpoint was trained with (anthropeco_train median weights, default flags)
DAMAGE_WEIGHTS = json.loads((pl.ANTH_DIR / "anthropeco2" / "segformer" / "damage_weights_median.json").read_text())
VAL_IDS = (SWEEP / "results" / "val_ids.txt").read_text().split()


def load_frozen_seg(device):
    """AnthropEco-Net, strict load, eval(), requires_grad=False everywhere."""
    seg = AnthropecoNet(pl.SEG_ARCH, encoder=pl.SEG_ENCODER, weights=None)
    ck = torch.load(pl.SEG_CKPT, map_location="cpu")
    seg.load_state_dict(ck["model"], strict=True)
    seg.eval().to(device)
    for p in seg.parameters():
        p.requires_grad_(False)
    return seg


def checksum(model):
    """SHA-256 over every state_dict tensor (key + raw bytes), keys sorted."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def normalize(x01):
    """[0,1] NCHW -> ImageNet-normalized (same constants as build_eval_tf)."""
    m = torch.tensor(IMAGENET_MEAN, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    return (x01 - m) / s


def luma(rgb):
    return sl.luma(rgb)


@torch.no_grad()
def apply_enhancer(enh, rgb_u8, device):
    """Enhancer at the input's native resolution; uint8 RGB in, uint8 RGB out."""
    x = torch.from_numpy(rgb_u8).to(device).permute(2, 0, 1)[None].float() / 255
    y = enh(x)[0].clamp(0, 1)
    return (y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()


def versions():
    import albumentations, cv2, segmentation_models_pytorch as smp, torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "torchvision": torchvision.__version__, "smp": smp.__version__,
            "albumentations": albumentations.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
