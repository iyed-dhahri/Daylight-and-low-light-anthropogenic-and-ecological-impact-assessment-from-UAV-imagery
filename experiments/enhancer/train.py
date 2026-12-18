#!/usr/bin/env python
"""Train the DCE-Net enhancer through the frozen AnthropEco-Net.

L = L_seg + lambda_kd * KD + lambda_tv * TV(alpha)
  L_seg = the loss the checkpoint was trained with (anthropeco_train.MTLLoss, default flags):
          Head A = CE (median class weights) + Dice, Head B = 0.5 * CE
  KD    = mean over heads of KL(p_day || p_enh), per-pixel, temperature 1, p_day without gradient
  TV    = enhancer.tv_loss on the 8 curve maps

Data: RescueNet train (cache/img1024, = build_eval_tf resize), darkened on the fly by darken.py
(rng seeded by (seed, epoch, index)), random 768x768 crop shared by day image, dark image and labels.
Validation every epoch (epoch 0 = before any update = identity = no conditioning), full images, evaluate.py
protocol: criterion = 1/2 (Head A + Head B mIoU) on the fixed generic-dark val set (data/val_dark);
val night_synt / night_kind are logged as monitors only. Early stopping on the criterion (patience 5).

    python train.py --name kd1_tv10 --lkd 1 --ltv 10
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import common as C
import evalcore as E
from darken import darken
from enhancer import DCENet, tv_loss

LUT_D, LUT_M = C.build_lut(C.RAW_TO_DAMAGE).numpy(), C.build_lut(C.RAW_TO_MACRO).numpy()


class DarkTrain(Dataset):
    def __init__(self, crop, seed, limit=0):
        self.ids = sorted(p.stem for p in (C.CACHE / "img1024" / "train").glob("*.png"))
        if limit:
            self.ids = self.ids[:limit]
        self.crop, self.seed, self.epoch = crop, seed, 0

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        sid = self.ids[i]
        day = np.array(Image.open(C.CACHE / "img1024" / "train" / f"{sid}.png"))
        raw = np.array(Image.open(C.CACHE / "lbl1024" / "train" / f"{sid}.png"))
        dark, _ = darken(day, rng)
        H, W = day.shape[:2]
        y0, x0 = int(rng.integers(0, H - self.crop + 1)), int(rng.integers(0, W - self.crop + 1))
        sl = (slice(y0, y0 + self.crop), slice(x0, x0 + self.crop))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a[sl])).permute(2, 0, 1).float() / 255
        raw = raw[sl]
        return t(day), t(dark), torch.from_numpy(LUT_D[raw]).long(), torch.from_numpy(LUT_M[raw]).long()


def kd_loss(logits_day, logits_enh):
    """KL(p_day || p_enh), mean over pixels (sum over classes)."""
    p = F.softmax(logits_day.float(), 1)
    return (p * (F.log_softmax(logits_day.float(), 1) - F.log_softmax(logits_enh.float(), 1))).sum(1).mean()


def val_sets():
    """name -> list of (loader, gt). Generic-dark val (selection) + the sweep's val renderings (monitor)."""
    gts = {sid: E.load_gt("val", sid) for sid in C.VAL_IDS}
    ld = lambda p: (lambda: C.pl.load_rgb(p))
    return {
        "dark": [(ld(C.HERE / "data" / "val_dark" / f"{s}.png"), gts[s]) for s in C.VAL_IDS],
        "synt": [(ld(C.sl.image_path("val", "night_synt", s)), gts[s]) for s in C.VAL_IDS],
        "kind": [(ld(C.sl.image_path("val", "night_kind", s)), gts[s]) for s in C.VAL_IDS],
    }


def validate(seg, enh, sets, device):
    enh.eval()
    op = lambda rgb: C.apply_enhancer(enh, rgb, device)
    out = {}
    for name, items in sets.items():
        a, b = E.eval_images(seg, items, device, op)
        out[f"{name}_A"], out[f"{name}_B"] = E.miou(a.sum(0)), E.miou(b.sum(0))
        out[f"{name}_crit"] = (out[f"{name}_A"] + out[f"{name}_B"]) / 2
    enh.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lkd", type=float, required=True)
    ap.add_argument("--ltv", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N train images, N val images")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = "cuda"
    out = C.HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    seg = C.load_frozen_seg(device)
    sha_before = C.checksum(seg)
    assert not any(p.requires_grad for p in seg.parameters())
    enh = DCENet().to(device)
    crit_seg = C.MTLLoss(damage_weight=torch.tensor(C.DAMAGE_WEIGHTS, device=device), macro_weight=0.5,
                         use_dice=True).to(device)
    ds = DarkTrain(args.crop, args.seed, args.limit)
    opt = torch.optim.AdamW(enh.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(ds) // args.bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    sets = val_sets()
    if args.limit:
        sets = {k: v[:args.limit] for k, v in sets.items()}
    meta = {"args": vars(args), "versions": C.versions(), "seg_sha256_before": sha_before,
            "loss": "MTLLoss (Head A: weighted CE + Dice; Head B: 0.5 * CE) + lkd * KD + ltv * TV",
            "n_train": len(ds), "steps_per_epoch": steps_per_epoch}
    print(json.dumps(meta, indent=1), flush=True)

    fields = ["epoch", "lr", "loss", "loss_seg", "loss_kd", "loss_tv", "dark_A", "dark_B", "dark_crit",
              "synt_A", "synt_B", "synt_crit", "kind_A", "kind_B", "kind_crit", "train_s", "val_s"]
    log = open(out / "log.csv", "w", newline="")
    w = csv.DictWriter(log, fieldnames=fields); w.writeheader()

    t0 = time.time()
    v = validate(seg, enh, sets, device)                      # epoch 0: identity
    row = {"epoch": 0, "lr": args.lr, "val_s": time.time() - t0, **v}
    w.writerow({k: row.get(k, "") for k in fields}); log.flush()
    print(f"[epoch 0 / identity] " + " ".join(f"{k} {v[k]:.4f}" for k in v), flush=True)
    best, best_ep, bad = v["dark_crit"], 0, 0
    torch.save({"model": enh.state_dict(), "epoch": 0, "val": v}, out / "best.pt")

    for epoch in range(1, args.epochs + 1):
        ds.epoch = epoch
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=True, generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        t0 = time.time()
        sums = np.zeros(4); n = 0
        for day, dark, dmg, mac in dl:
            day, dark = day.to(device, non_blocking=True), dark.to(device, non_blocking=True)
            dmg, mac = dmg.to(device, non_blocking=True), mac.to(device, non_blocking=True)
            y, alpha = enh(dark)                               # enhancer in fp32
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = seg(C.normalize(y))
                if args.lkd > 0:
                    with torch.no_grad():
                        od = seg(C.normalize(day))
            o = {k: t.float() for k, t in o.items()}
            l_seg, _, _ = crit_seg(o, dmg, mac)
            l_kd = (0.5 * (kd_loss(od["pred_damage"], o["pred_damage"]) + kd_loss(od["pred_macro"], o["pred_macro"]))
                    if args.lkd > 0 else torch.zeros((), device=device))
            l_tv = tv_loss(alpha)
            loss = l_seg + args.lkd * l_kd + args.ltv * l_tv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            sums += [loss.item(), l_seg.item(), l_kd.item(), l_tv.item()]; n += 1
            if n % 100 == 0:
                print(f"  e{epoch} it{n}/{steps_per_epoch} loss {sums[0] / n:.4f}", flush=True)
        train_s = time.time() - t0
        t1 = time.time()
        v = validate(seg, enh, sets, device)
        row = {"epoch": epoch, "lr": sched.get_last_lr()[0], "loss": sums[0] / n, "loss_seg": sums[1] / n,
               "loss_kd": sums[2] / n, "loss_tv": sums[3] / n, "train_s": train_s, "val_s": time.time() - t1, **v}
        w.writerow({k: row.get(k, "") for k in fields}); log.flush()
        print(f"[epoch {epoch}] loss {row['loss']:.4f} (seg {row['loss_seg']:.4f} kd {row['loss_kd']:.4f} "
              f"tv {row['loss_tv']:.5f}) | " + " ".join(f"{k} {v[k]:.4f}" for k in v) +
              f" | {train_s:.0f}s + {row['val_s']:.0f}s | peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        torch.save({"model": enh.state_dict(), "epoch": epoch, "val": v}, out / "last.pt")
        if v["dark_crit"] > best:
            best, best_ep, bad = v["dark_crit"], epoch, 0
            torch.save({"model": enh.state_dict(), "epoch": epoch, "val": v}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[early stop] no improvement for {args.patience} epochs", flush=True)
                break
    sha_after = C.checksum(seg)
    meta.update({"seg_sha256_after": sha_after, "seg_unchanged": sha_after == sha_before,
                 "best_epoch": best_ep, "best_dark_crit": best, "last_epoch": epoch,
                 "best_val": torch.load(out / "best.pt")["val"]})
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] best epoch {best_ep} dark_crit {best:.4f} | AnthropEco-Net unchanged: {sha_after == sha_before}")


if __name__ == "__main__":
    main()
