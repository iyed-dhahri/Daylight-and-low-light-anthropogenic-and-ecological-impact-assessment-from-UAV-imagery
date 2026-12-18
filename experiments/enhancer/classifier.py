#!/usr/bin/env python
"""Step 4b: three day/night classifiers, selected on validation only
(val = the 150 day images of results/val_ids.txt + the fixed generic-dark versions, data/val_dark).

1. off-the-shelf MobileNetV2: Day-Night-Classifier/evaluate_folders.py (load_model, predict) unchanged (500x500)
2. luminance rule: night iff mean BT.601 luma of a 256-px-long-side downsample (cv2 INTER_AREA) < tau;
   tau in [20, 120] step 1 maximizing val balanced accuracy (ties: median of the tied values, rounded down)
3. fine-tuned aerial MobileNetV2: init from models/mbv2_best_model.pth; RescueNet train (cache/img1024);
   day = original + photometric jitter (exposure x U[0.6,1.4] in linear light, contrast and saturation
   x U[0.8,1.2]); night = darken.py. Whole image resized to 224x224 (INTER_AREA), ImageNet norm.
   AdamW lr 1e-4, wd 1e-4, batch 64, 10 epochs; select on val balanced accuracy (tie: lower val loss).

    python classifier.py train      # -> runs/classifier/{best.pt,log.csv}
    python classifier.py eval       # -> results/classifiers.json, results/classifier_preds_test.csv
"""
import csv
import json
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import common as C
from darken import darken, srgb_to_linear, linear_to_srgb

sys.path.insert(0, str(C.JOURNAL / "Day-Night-Classifier"))
from evaluate_folders import load_model as load_mbv2_offshelf, predict as predict_offshelf  # noqa: E402

CLF_W = C.pl.CLF_WEIGHTS   # off-the-shelf MobileNetV2 weights (fetched, see weights/README.md)
OUT = C.HERE / "runs" / "classifier"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
SIZE = 224


def to_input(rgb_u8):
    x = cv2.resize(rgb_u8, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return (torch.from_numpy(x).permute(2, 0, 1).float() / 255 - MEAN) / STD


def luma256(rgb_u8):
    h, w = rgb_u8.shape[:2]
    s = 256 / max(h, w)
    return C.luma(cv2.resize(rgb_u8, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA))


def jitter(rgb_u8, rng):
    x = srgb_to_linear(rgb_u8.astype(np.float32) / 255) * rng.uniform(0.6, 1.4)
    x = np.clip(linear_to_srgb(np.clip(x, 0, 1)), 0, 1)
    m = x.mean()
    x = np.clip(m + (x - m) * rng.uniform(0.8, 1.2), 0, 1)                         # contrast
    g = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    x = np.clip(g + (x - g) * rng.uniform(0.8, 1.2), 0, 1)                         # saturation
    return (x * 255).round().astype(np.uint8)


class TrainSet(Dataset):
    def __init__(self):
        self.ids = sorted(p.stem for p in (C.CACHE / "img1024" / "train").glob("*.png"))
        self.epoch = 0

    def __len__(self):
        return 2 * len(self.ids)

    def __getitem__(self, i):
        rng = np.random.default_rng([C.SEED, 7, self.epoch, i])
        day = np.array(Image.open(C.CACHE / "img1024" / "train" / f"{self.ids[i // 2]}.png"))
        if i % 2 == 0:
            return to_input(jitter(day, rng)), 0                                   # 0 = day
        return to_input(darken(day, rng)[0]), 1                                     # 1 = night


def val_items():
    day = [(C.sl.image_path("val", "day", s), 0) for s in C.VAL_IDS]
    dark = [(C.HERE / "data" / "val_dark" / f"{s}.png", 1) for s in C.VAL_IDS]
    return day + dark


def balanced_acc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 0.5 * ((p[y == 0] == 0).mean() + (p[y == 1] == 1).mean())


@torch.no_grad()
def predict_ft(model, rgbs, device):
    x = torch.stack([to_input(r) for r in rgbs]).to(device)
    return model(x).argmax(1).cpu().numpy()


def train():
    torch.manual_seed(C.SEED)
    dev = "cuda"
    model = load_mbv2_offshelf(str(CLF_W), dev)
    model.train()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = TrainSet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    vitems = val_items()
    vx = torch.stack([to_input(C.pl.load_rgb(p)) for p, _ in vitems])
    vy = np.array([y for _, y in vitems])

    def validate():
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(vx[i:i + 64].to(dev)) for i in range(0, len(vx), 64)]).cpu()
        model.train()
        return balanced_acc(vy, logits.argmax(1).numpy()), lossf(logits, torch.from_numpy(vy)).item()

    log = open(OUT / "log.csv", "w", newline="")
    w = csv.writer(log); w.writerow(["epoch", "train_loss", "val_bal_acc", "val_loss", "seconds"])
    ba, vl = validate()
    w.writerow([0, "", ba, vl, 0]); log.flush()
    print(f"[clf epoch 0 / init] val balanced acc {ba:.4f} loss {vl:.4f}", flush=True)
    best = (ba, -vl, 0)
    torch.save(model.state_dict(), OUT / "best.pt")
    for epoch in range(1, 11):
        ds.epoch = epoch
        dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=16, drop_last=True,
                        generator=torch.Generator().manual_seed(epoch))
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            loss = lossf(model(x.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        ba, vl = validate()
        w.writerow([epoch, tot / n, ba, vl, time.time() - t0]); log.flush()
        print(f"[clf epoch {epoch}] train loss {tot / n:.4f} | val balanced acc {ba:.4f} loss {vl:.4f} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if (ba, -vl) > best[:2]:
            best = (ba, -vl, epoch)
            torch.save(model.state_dict(), OUT / "best.pt")
    (OUT / "summary.json").write_text(json.dumps({"best_epoch": best[2], "val_bal_acc": best[0],
                                                  "val_loss": -best[1], "init": str(CLF_W)}, indent=2))
    print(f"[clf] best epoch {best[2]} val balanced acc {best[0]:.4f}")


def latency_ms(fn, n=50, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts))


def evaluate():
    dev = "cuda"
    # ---- tau on validation ----
    vitems = val_items()
    vl = np.array([luma256(C.pl.load_rgb(p)) for p, _ in vitems])
    vy = np.array([y for _, y in vitems])
    taus = np.arange(20, 121)
    bas = np.array([balanced_acc(vy, (vl < t).astype(int)) for t in taus])
    tied = taus[bas == bas.max()]
    tau = int(tied[(len(tied) - 1) // 2])
    print(f"[luma] val balanced acc max {bas.max():.4f} for tau in [{tied.min()}, {tied.max()}] -> tau = {tau}")

    off = load_mbv2_offshelf(str(CLF_W), dev)
    ft = load_mbv2_offshelf(str(CLF_W), dev)
    ft.load_state_dict(torch.load(OUT / "best.pt", map_location=dev))
    ft.eval()
    val_ft = np.concatenate([predict_ft(ft, [C.pl.load_rgb(p) for p, _ in vitems[i:i + 50]], dev)
                             for i in range(0, len(vitems), 50)])
    val_off = np.array([predict_offshelf(off, p, dev) == "night" for p, _ in vitems]).astype(int)

    # ---- test ----
    rows = []
    for sid in C.sl.split_ids("test"):
        for subset in ("day", "night_synt", "night_kind"):
            p = C.sl.image_path("test", subset, sid)
            rgb = C.pl.load_rgb(p)
            lum = luma256(rgb)
            rows.append({"id": sid, "set": subset, "true": "day" if subset == "day" else "night",
                         "pred_offshelf": predict_offshelf(off, p, dev), "luma256": lum,
                         "pred_luma": "night" if lum < tau else "day",
                         "pred_finetuned": "night" if predict_ft(ft, [rgb], dev)[0] == 1 else "day"})
    with open(C.RESULTS / "classifier_preds_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # consistency with the earlier evaluation's off-the-shelf predictions
    prev = {(r["id"], r["subset"]): r["pred"] for r in csv.DictReader(open(C.JOURNAL / "results/eval/per_image.csv"))}
    agree_prev = np.mean([prev[(r["id"], r["set"])] == r["pred_offshelf"] for r in rows])

    def metrics(key):
        out = {}
        for g, sets in (("day", ["day"]), ("night_synt", ["night_synt"]), ("night_kind", ["night_kind"]),
                        ("all_nights", ["night_synt", "night_kind"])):
            rs = [r for r in rows if r["set"] in sets]
            acc = np.mean([r[key] == r["true"] for r in rs])
            out[g] = {"n": len(rs), "accuracy": float(acc)}
            if g == "day":
                out[g]["false_night_rate"] = float(1 - acc)
            else:
                out[g]["false_day_rate"] = float(1 - acc)
        return out

    # ---- size / latency (batch 1) ----
    n_par = sum(p.numel() for p in off.parameters())
    x500 = torch.randn(1, 3, 500, 500); x224 = torch.randn(1, 3, SIZE, SIZE)
    img1024 = np.array(Image.open(C.HERE / "data" / "val_dark" / f"{C.VAL_IDS[0]}.png"))
    with torch.no_grad():
        lat = {"offshelf_gpu_ms_500": latency_ms(lambda: (off(x500.to(dev)), torch.cuda.synchronize())),
               "finetuned_gpu_ms_224": latency_ms(lambda: (ft(x224.to(dev)), torch.cuda.synchronize()))}
        off_c, ft_c = off.cpu(), ft.cpu()
        lat["offshelf_cpu_ms_500"] = latency_ms(lambda: off_c(x500), n=20)
        lat["finetuned_cpu_ms_224"] = latency_ms(lambda: ft_c(x224), n=20)
    lat["luma_rule_cpu_ms_1024_input"] = latency_ms(lambda: luma256(img1024) < tau, n=200)
    res = {"tau": tau, "tau_tied_range": [int(tied.min()), int(tied.max())], "val_bal_acc_luma": float(bas.max()),
           "val_bal_acc_offshelf": float(balanced_acc(vy, val_off)), "val_bal_acc_finetuned": float(balanced_acc(vy, val_ft)),
           "val_luma_day_mean": float(vl[vy == 0].mean()), "val_luma_dark_mean": float(vl[vy == 1].mean()),
           "offshelf_agrees_with_earlier_eval": float(agree_prev),
           "test": {k: metrics(k) for k in ("pred_offshelf", "pred_luma", "pred_finetuned")},
           "params": {"offshelf": n_par, "finetuned": n_par, "luma_rule": 0}, "latency": lat,
           "cpu_threads": torch.get_num_threads(), "gpu": torch.cuda.get_device_name(0),
           "finetune": json.loads((OUT / "summary.json").read_text())}
    (C.RESULTS / "classifiers.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
