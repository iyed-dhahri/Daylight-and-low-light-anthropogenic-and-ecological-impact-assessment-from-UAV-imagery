#!/usr/bin/env python
"""Generic training darkening generator (never the twilight or KinD renderings).

darken(rgb_u8, rng) -> (dark_u8, params). Steps, on sRGB in [0, 1]:
 1. linearize (inverse sRGB EOTF)
 2. exposure x k, k log-uniform in [1/32, 1/4]
 3. Poisson-Gaussian noise, heteroscedastic Gaussian approximation
      y = x + N(0, lambda_shot * x + lambda_read)
    with the high-ISO ranges of Brooks et al., "Unprocessing images for learned raw denoising" (CVPR 2019):
      log(lambda_shot) ~ U[log 1e-4, log 1.2e-2]
      log(lambda_read) = 2.18 log(lambda_shot) + 1.20 + N(0, 0.26)
 4. colour cast: per-channel gains; p = 0.5 neutral-random  U[0.8, 1.2]^3,
                                    p = 0.5 warm (sodium-like) R U[1.05,1.2], G U[0.9,1.05], B U[0.8,0.9]
 5. Gaussian blur, sigma ~ U[0, 1] px (skipped below 0.05)
 6. clip, sRGB encode, quantize to 8 bits; p = 0.5 JPEG with quality ~ U{70..95}

    python darken.py examples        # 8 training examples -> examples/
    python darken.py val             # fixed (seed 0) generic-dark val set on results/val_ids -> data/val_dark/
"""
import json
import sys

import cv2
import numpy as np


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def darken(rgb_u8, rng):
    x = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)                         # 1
    k = float(np.exp(rng.uniform(np.log(1 / 32), np.log(1 / 4))))
    x = x * k                                                                     # 2
    log_shot = rng.uniform(np.log(1e-4), np.log(1.2e-2))                          # 3
    log_read = 2.18 * log_shot + 1.20 + rng.normal(0, 0.26)
    shot, read = float(np.exp(log_shot)), float(np.exp(log_read))
    x = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(np.maximum(shot * x + read, 0))
    warm = bool(rng.random() < 0.5)                                               # 4
    if warm:
        gains = np.array([rng.uniform(1.05, 1.2), rng.uniform(0.9, 1.05), rng.uniform(0.8, 0.9)], np.float32)
    else:
        gains = rng.uniform(0.8, 1.2, size=3).astype(np.float32)
    x = x * gains
    sigma = float(rng.uniform(0, 1))                                              # 5
    if sigma >= 0.05:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    y = np.clip(np.rint(linear_to_srgb(np.clip(x, 0, 1)) * 255), 0, 255).astype(np.uint8)   # 6
    q = None
    if rng.random() < 0.5:
        q = int(rng.integers(70, 96))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(y, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        y = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return y, {"k": k, "lambda_shot": shot, "lambda_read": read, "warm": warm, "gains": gains.tolist(),
               "blur_sigma": sigma, "jpeg_q": q}


def main():
    from PIL import Image
    import common as C
    mode = sys.argv[1]
    src = C.CACHE / "img1024"
    if mode == "examples":
        out = C.HERE / "examples"
        out.mkdir(exist_ok=True)
        rng = np.random.default_rng(C.SEED)
        train_ids = sorted(p.stem for p in (C.CACHE / "img1024" / "train").glob("*.png"))
        rows = []
        for sid in rng.choice(train_ids, 8, replace=False):
            day = np.array(Image.open(src / "train" / f"{sid}.png"))
            dark, prm = darken(day, rng)
            Image.fromarray(np.concatenate([dark, day], 1)).resize((1024, 512), Image.BILINEAR).save(
                out / f"train_{sid}_dark_vs_day.jpg", quality=92)
            rows.append({"id": str(sid), "luma_dark": C.luma(dark), "luma_day": C.luma(day), **prm})
        (out / "params.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows, indent=1))
    elif mode == "val":
        out = C.HERE / "data" / "val_dark"
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(C.SEED)
        rows = []
        for sid in C.VAL_IDS:
            dark, prm = darken(np.array(Image.open(src / "val" / f"{sid}.png")), rng)
            Image.fromarray(dark).save(out / f"{sid}.png")
            rows.append({"id": sid, "luma": C.luma(dark), **prm})
        (out / "params.json").write_text(json.dumps(rows, indent=1))
        lum = np.array([r["luma"] for r in rows])
        print(f"[val_dark] {len(rows)} images, mean luma {lum.mean():.2f} "
              f"(p5 {np.percentile(lum, 5):.1f}, p50 {np.median(lum):.1f}, p95 {np.percentile(lum, 95):.1f})")


if __name__ == "__main__":
    main()
