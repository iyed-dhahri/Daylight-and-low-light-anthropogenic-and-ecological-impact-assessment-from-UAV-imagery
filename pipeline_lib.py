"""Shared glue for run_pipeline.py and evaluate.py.

Every model is loaded and run through its own repo's code; this module only
routes images between them:
  Day/Night classifier : Day-Night-Classifier/evaluate_folders.py  (load_model, predict)
  Block A  (KinD)      : IIDAMNet/Kind/evaluate.py::process_images, run in a
                         subprocess by kind_runner.py (KinD is TensorFlow)
  Block B  (AnthropEco): AnthopecoNet/anthropeco_train.py + anthropeco_gridder_tur.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

ROOT = Path(__file__).resolve().parent
CLF_DIR = ROOT / "Day-Night-Classifier"
ANTH_DIR = ROOT / "AnthopecoNet"
for _d in (CLF_DIR, ANTH_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import cv2
import numpy as np
import torch
from PIL import Image

from evaluate_folders import load_model as _load_day_night, predict as _predict_day_night
from anthropeco_train import (AnthropecoNet, build_eval_tf, DAMAGE_COLORS, DAMAGE_NAMES,
                              MACRO_COLORS, MACRO_NAMES)
from anthropeco_gridder_tur import (
    load_classifier, load_turbidity, process_image, postprocess_eco_map,
    compute_turbidity, colorize_eco, overlay_classmap, make_legend_handles,
    TURBIDITY_COLORS, ECO_MAP_COLORS, ECO_MAP_LABELS,
)

Image.MAX_IMAGE_PIXELS = None

# weights are not distributed with the code: place them in $TETCI_WEIGHTS (default <repo>/weights), see weights/README.md
WEIGHTS = Path(os.environ.get("TETCI_WEIGHTS", ROOT / "weights"))
CLF_WEIGHTS = WEIGHTS / "mbv2_best_model.pth"
SEG_ARCH, SEG_ENCODER = "segformer", "mit_b2"
SEG_CKPT = WEIGHTS / "best_segformer.pth"
ECO_CKPT = WEIGHTS / "eco_cls2_best.pth"
TURB_CKPT = WEIGHTS / "turbidity_best.pth"
KIND_RATIO = 3.0          # night->day exposure ratio for Block A (chosen by the author)
EVAL_SIZE = 1024          # Block B eval resolution (anthropeco_train/eval/gridder default)

# Block B expert settings = anthropeco_gridder_tur.py argparse defaults
GRID_DEFAULTS = dict(patch=128, stride=64, conf=0.5, gate_mode="dilated",
                     water_buffer=30, min_area=200)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def assert_weights_loaded(model, state_dict, name):
    """The repo loaders use strict=False. Check every model tensor really came
    from the checkpoint, so a silent partial load can never produce numbers."""
    msd = model.state_dict()
    missing = [k for k in msd if k not in state_dict]
    differ = [k for k in msd if k in state_dict
              and not torch.equal(msd[k].cpu(), state_dict[k].cpu())]
    if missing or differ:
        raise RuntimeError(f"[{name}] checkpoint did not load: {len(missing)} missing, "
                           f"{len(differ)} differing tensors (e.g. {(missing + differ)[:3]})")


# ---------------------------------------------------------------------------
# Day/Night classifier
# ---------------------------------------------------------------------------
def load_day_night(device):
    return _load_day_night(str(CLF_WEIGHTS), device)      # strict load_state_dict


def classify(model, path, device):
    """'day' / 'night' via evaluate_folders.predict (predict_mbv2 preprocessing)."""
    pred = _predict_day_night(model, path, device)
    if pred is None:
        raise RuntimeError(f"classifier could not read {path}")
    return pred


# ---------------------------------------------------------------------------
# Block A (KinD night->day)
# ---------------------------------------------------------------------------
def run_kind(paths, work_dir, ratio=KIND_RATIO):
    """Night->day for `paths`; returns {path: KinD output path}.

    Outputs already in <work_dir>/ratio<r>/ are reused, so an interrupted or
    repeated run only processes what is missing.
    """
    paths = [Path(p) for p in paths]
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("run_kind: input file names must be unique (outputs are keyed by name)")
    out_dir = Path(work_dir) / f"ratio{ratio:g}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # process_images() writes <OUTPUT_DIR>/kind_<filename>
    result = {p: out_dir / f"kind_{p.name}" for p in paths}
    todo = [p for p in paths if not result[p].exists()]
    if todo:
        # process_images() globs its whole INPUT_DIR, so stage only pending files
        stage = Path(tempfile.mkdtemp(dir=work_dir, prefix="stage_"))
        try:
            for p in todo:
                (stage / p.name).symlink_to(p.resolve())
            subprocess.run([sys.executable, str(ROOT / "kind_runner.py"), "--in", str(stage),
                            "--out", str(out_dir), "--ratio", str(ratio)], check=True)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        missing = [p for p in todo if not result[p].exists()]
        if missing:
            raise RuntimeError(f"KinD produced no output for {len(missing)} images, e.g. {missing[0]}")
    return result


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def block_b_input(path, kind_path=None):
    """RGB fed to Block B. Day route: the image itself. Night route: the KinD
    output (713x713, fixed by Kind/evaluate.py) resized back to the input size
    so the three masks stay pixel-aligned with the input image."""
    if kind_path is None:
        return load_rgb(path)
    w, h = Image.open(path).size
    return cv2.resize(load_rgb(kind_path), (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Block B (AnthropEco-Net)
# ---------------------------------------------------------------------------
class BlockB:
    def __init__(self, device, eval_size=EVAL_SIZE, experts=True):
        self.device = device
        seg = AnthropecoNet(SEG_ARCH, encoder=SEG_ENCODER, weights=None)
        ck = torch.load(SEG_CKPT, map_location="cpu")
        seg.load_state_dict(ck["model"], strict=True)
        self.seg = seg.eval().to(device)
        print(f"[seg] loaded {SEG_CKPT} (epoch {ck.get('epoch')}, strict)")
        self.tf = build_eval_tf(eval_size)
        if experts:
            self.cls, self.cls_classes, self.cls_size, self.vbc = load_classifier(str(ECO_CKPT), device)
            assert_weights_loaded(self.cls, torch.load(ECO_CKPT, map_location="cpu")["model"], "eco")
            self.turb, self.turb_classes, self.turb_size = load_turbidity(str(TURB_CKPT), device)
            assert_weights_loaded(self.turb, torch.load(TURB_CKPT, map_location="cpu")["model"], "turbidity")

    def seg_input(self, rgb):
        """Same call as anthropeco_gridder_tur.main (resize to eval size + ImageNet norm)."""
        x = self.tf(image=rgb, mask=np.zeros(rgb.shape[:2], np.uint8))["image"]
        return x.unsqueeze(0).to(self.device)

    def masks(self, rgb, patch, stride, conf, gate_mode, water_buffer, min_area):
        """Three native-resolution masks, as in anthropeco_gridder_tur.main with
        --turbidity-mode with: damage (Head A), ecological map, turbidity map."""
        eco_map, _, _, a_map, _, is_water = process_image(
            self.seg, self.cls, self.cls_classes, self.cls_size, self.vbc, rgb,
            self.seg_input(rgb), self.device, patch, stride, conf, gate_mode, water_buffer,
            do_eco=True)
        eco_map = postprocess_eco_map(eco_map, is_water, water_buffer=water_buffer,
                                      min_area=min_area, do_morph=True)
        turb_map, _ = compute_turbidity(a_map, rgb, self.turb, self.turb_classes, self.turb_size,
                                        patch, stride, conf, self.device)
        return a_map.astype(np.uint8), eco_map, turb_map


def overlay_panels(rgb_in, damage=None, macro=None, eco=None, turb=None, gt_damage=None,
                   turb_labels=None, alpha=0.5):
    """(title, overlaid RGB, legend handles) per given mask, all drawn on
    rgb_in = the image Block B actually saw (KinD day image for night routes).
    Colours are the repos' own palettes; 255 (ignore / not scored) is left bare."""
    specs = [("GT damage", gt_damage, DAMAGE_COLORS, DAMAGE_NAMES),
             ("Head A: damage", damage, DAMAGE_COLORS, DAMAGE_NAMES),
             ("Head B: natural / anthropogenic", macro, MACRO_COLORS, MACRO_NAMES),
             ("Ecological map", eco, ECO_MAP_COLORS, ECO_MAP_LABELS),
             ("Water turbidity (exploratory)", turb, TURBIDITY_COLORS, turb_labels)]
    return [(title, overlay_classmap(rgb_in, m, pal, alpha), make_legend_handles(pal, names))
            for title, m, pal, names in specs if m is not None]


def save_panels(out_path, panels, suptitle, ncols=3, max_side=1400):
    """Grid figure of (title, rgb, legend handles or None) panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncols = min(ncols, len(panels))
    nrows = -(-len(panels) // ncols)
    h, w = panels[0][1].shape[:2]
    s = min(1.0, max_side / max(h, w))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.2 * nrows * h / w + 0.5), squeeze=False,
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img, handles) in zip(axes.flat, panels):
        if s < 1:
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                             interpolation=cv2.INTER_AREA)
        ax.imshow(img); ax.set_title(title, fontsize=10)
        if handles:
            ax.legend(handles=handles, fontsize=6, loc="lower right", framealpha=0.75,
                      ncol=2 if len(handles) > 4 else 1)
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def colorize_masks(damage, eco, turb):
    turb_rgb = np.zeros((*turb.shape, 3), np.uint8)       # 255 (not scored) stays black
    for lvl in range(len(TURBIDITY_COLORS)):
        turb_rgb[turb == lvl] = TURBIDITY_COLORS[lvl]
    return DAMAGE_COLORS[damage], colorize_eco(eco), turb_rgb
