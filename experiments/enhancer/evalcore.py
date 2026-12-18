"""Per-image evaluation through Block B, identical to journal/evaluate.py (and ../sweep/sweep_eval.py):
image (uint8, native size) -> [optional conditioning operator at native size -> uint8] ->
build_eval_tf(1024) -> predict_probs (no TTA) -> IoUMeter confusion matrices vs GT resized to 1024 (nearest).
"""
import albumentations as A
import numpy as np
import torch
from PIL import Image

import common as C
from anthropeco_train import build_eval_tf
from anthropeco_eval import predict_probs

_GT_TF = A.Compose([C._resize(C.EVAL_SIZE)])
_SEG_TF = build_eval_tf(C.EVAL_SIZE)
_LUT_D, _LUT_M = C.build_lut(C.RAW_TO_DAMAGE), C.build_lut(C.RAW_TO_MACRO)


def load_gt(split, sid):
    """(gt_damage, gt_macro) uint8 1024x1024 (255 = ignore), exactly as evaluate.py."""
    raw = np.array(Image.open(C.sl.GT_DIRS[split] / f"{sid}_lab.png"))
    if raw.ndim == 3:
        raw = raw[..., 0]
    raw = _GT_TF(image=np.zeros(raw.shape, np.uint8), mask=raw)["mask"]
    raw_t = torch.from_numpy(raw).long().clamp_(0, 255)
    return _LUT_D[raw_t].numpy().astype(np.uint8), _LUT_M[raw_t].numpy().astype(np.uint8)


def seg_input(rgb_u8, device):
    x = _SEG_TF(image=rgb_u8, mask=np.zeros(rgb_u8.shape[:2], np.uint8))["image"]
    return x.unsqueeze(0).to(device)


@torch.no_grad()
def predict(seg, rgb_u8, device):
    """(Head A probs, Head B probs) at 1024, float32."""
    return predict_probs(seg, seg_input(rgb_u8, device))


def cms(d_p, m_p, gt, device):
    gt_d = torch.from_numpy(gt[0]).long().to(device)[None]
    gt_m = torch.from_numpy(gt[1]).long().to(device)[None]
    md, mm = C.IoUMeter(C.N_DAMAGE), C.IoUMeter(C.N_MACRO)
    md.update(d_p, gt_d); mm.update(m_p, gt_m)
    return md.cm.numpy(), mm.cm.numpy()


@torch.no_grad()
def eval_images(seg, items, device, op=None):
    """items: list of (rgb_u8 loader callable, gt). op: callable rgb_u8 -> rgb_u8 or None.
    Returns summed (cmA, cmB) and per-image lists."""
    A_, B_ = [], []
    for load, gt in items:
        rgb = load()
        if op is not None:
            rgb = op(rgb)
        d_p, m_p = predict(seg, rgb, device)
        a, b = cms(d_p, m_p, gt, device)
        A_.append(a); B_.append(b)
    return np.stack(A_), np.stack(B_)


def miou(cm):
    return C.sl.miou(cm)
