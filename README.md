# A Unified Single-Pass Framework for Day-and-Night Anthropogenic and Ecological Disaster Impact Assessment from UAV Imagery

Post-disaster UAV segmentation models are trained on daylight imagery and degrade at night. We study an
illumination-aware pipeline in front of a **frozen** multi-task segmentation network, AnthropEco-Net
(SegFormer MiT-B2, Head A: 6-class damage map, Head B: natural vs anthropogenic):

**luminance day/night classifier → (night only) task-driven low-light enhancer → AnthropEco-Net**

The enhancer is a small Zero-DCE-style curve estimator (79k parameters). It is trained *through* the frozen
segmentation network with its own segmentation loss, on a generic synthetic darkening that is never used at
test time. We compare it with no conditioning, the KinD retinex enhancer and the pretrained (perceptual)
Zero-DCE, with paired-bootstrap confidence intervals, on two synthetic night versions of the RescueNet test
set (twilight-style and KinD-dark). The repository contains every script used for the numbers, tables and
figures of the paper, and the small result files (tables, per-image confusion matrices) that back them.

## Repository layout

```
pipeline_lib.py, plot_results.py      AnthropEco-Net wrapper (Block B), ecological / turbidity experts, plots
AnthopecoNet/                         AnthropEco-Net model, training and evaluation code
Day-Night-Classifier/                 wrapper for the off-the-shelf MobileNetV2 day/night classifier
data_tools/                           twilight-style day-to-night renderer
experiments/sweep/                    KinD sweep, reproduction check, shared evaluation helpers   (Table III)
experiments/enhancer/                 darkening generator, enhancer, training, classifiers, resize control
experiments/pipeline_v2/              end-to-end evaluation, bootstrap CIs, tables, latency, figures (Tables IV-IX)
scripts/                              one entry point per paper result (00 ... 07)
third_party/                          fetch notes for KinD, Zero-DCE, Day-Night-Classifier (not redistributed)
weights/                              weight file names and checksums (no weights are distributed)
results/eval/                         decisions of the earlier pipeline (MobileNetV2 + KinD), for the "old pipeline" row
experiments/*/results/                result files of the paper (LaTeX tables, CSV/JSON, per-image confusion matrices)
```

## Installation

Python 3.11, CUDA 12.4 (versions used for the paper):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/00_fetch_third_party.sh     # KinD, Zero-DCE, Day-Night-Classifier, at pinned commits, SHA-256 checked
```

KinD's Restoration-net checkpoint is not on GitHub: download it from the links in the KinD README and copy it
to `third_party/KinD/checkpoint/Restoration_net_train/` (see `third_party/README.md`). TensorFlow is only
needed for the KinD baseline and runs on CPU.

## Data

The datasets are **not redistributed**. Download them from their providers:

* **RescueNet** (train / val / test, CC BY-NC-ND 4.0): [figshare](https://springernature.figshare.com/collections/RescueNet_A_High_Resolution_UAV_Semantic_Segmentation_Benchmark_Dataset_for_Natural_Disaster_Damage_Assessment/6647354/1) — paper: [Scientific Data 2023](https://www.nature.com/articles/s41597-023-02799-4)
* **FloodNet** (only image `11483` of the test split, turbidity figure): [BinaLab/FloodNet-Supervised_v1.0](https://github.com/BinaLab/FloodNet-Supervised_v1.0)
* **FAS — Flood Area Segmentation** (only image `1011`, turbidity figure): [Kaggle](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation)

Expected layout (root = `$TETCI_DATA`, default `./DATA`):

```
DATA/train/images/<id>.jpg   DATA/train/labels/<id>_lab.png
DATA/val/images/<id>.jpg     DATA/val/labels/<id>_lab.png
DATA/test/images/<id>.jpg    DATA/test/labels/<id>_lab.png
DATA/testorg/test-night-imgtrad/trad_night_<id>.jpg        # twilight-style night test set
DATA/testorg/test/test-org-img-kind/kind_<id>.jpg          # KinD-dark night test set
```

The two night test sets are rendered by `scripts/01_prepare_night_test_sets.sh` (see *Known differences*).
The validation night sets and the generic darkening are rendered by the scripts themselves. For the
turbidity figure, set `TETCI_EXTERNAL` (default `./DATA_EXTERNAL`) to a folder containing
`floodnet/test/images/11483.jpg` and `data_flood/Image/1011.jpg`.

## Weights

**No weights are distributed.** `weights/README.md` lists every file, how to obtain or retrain it, and the
SHA-256 of the file used in the paper. The enhancer and the fine-tuned classifier are retrained by the scripts
below; AnthropEco-Net is trained with `AnthopecoNet/anthropeco_train.py --arch segformer`.

## Reproducing the paper

Run from the repository root, in this order (each script lists the commands it runs). Every script writes
next to the committed result files, so the committed files can be compared with a fresh run.

| step | command | paper result | main outputs |
|---|---|---|---|
| 0 | `bash scripts/00_fetch_third_party.sh` | — | `third_party/`, `weights/mbv2_best_model.pth` |
| 1 | `bash scripts/01_prepare_night_test_sets.sh` | night test sets | `DATA/testorg/...` |
| 2 | `bash scripts/02_kind_sweep.sh` | **Table III** (KinD sweep), reproduction check | `experiments/sweep/results/table_rows.tex`, `sweep_validation.csv`, `reproduction.json` |
| 3 | `bash scripts/03_train_enhancer.sh` | enhancer training (4-run grid), resize control, sanity checks | `experiments/enhancer/runs/*/log.csv`, `results/selection.json`, `sanity.json`, `step0_resize.json` |
| 4 | `bash scripts/04_classifiers.sh` | **Table VII** (classifier comparison) | `experiments/enhancer/results/classifiers.json`, `classifier_preds_test.csv` |
| 5 | `bash scripts/05_final_eval.sh` | end-to-end evaluation; inputs of **Tables IV–VI, IX** | `experiments/pipeline_v2/results/results.json`, `results/final/cms_*.npz` |
| 6 | `bash scripts/06_cost.sh [gpu\|cpu]` | **Table VIII** (latency, size) | `experiments/pipeline_v2/results/final/cost_*.json` |
| 7 | `bash scripts/07_report_and_figures.sh [--candidates]` | **Tables IV–IX** with bootstrap CIs, qualitative figures | `experiments/pipeline_v2/results/final/table_*.tex`, `deltas.csv`, `final_numbers.json`, `figs/` |

Result files per table (all under `experiments/pipeline_v2/results/final/` unless stated):

| table | content | file |
|---|---|---|
| III | KinD conditioning sweep | `experiments/sweep/results/table_rows.tex`, `sweep_validation.csv` |
| IV, V | conditioning operators, end-to-end (luminance gate), paired-bootstrap Δ and 95% CI | `table_operators.tex`, `deltas.csv` |
| VI | per-class IoU | `table_perclass.tex` |
| VII | day/night classifiers | `table_classifier.tex` |
| VIII | latency and size | `table_cost.tex` |
| IX | ecological gates (water / natural IoU with the day prediction) | `final_numbers.json` (`eco`), `report_tables.md` |
| — | resize-only control | `table_resize.tex` |

**Bootstrap.** Every confidence interval of the paper comes from `final_report.py`: 2000 resamples of the image
indices within each group (seed 0), the same indices for every operator, mIoU recomputed from summed
per-image confusion matrices. Because the per-image confusion matrices are committed
(`experiments/pipeline_v2/results/final/cms_*.npz`), `python experiments/pipeline_v2/final_report.py`
recomputes all tables and CIs without the datasets or a GPU (the latency table needs the `cost_*.json` files,
also committed).

**Protocol.** No test-time augmentation; image and ground truth resized to 1024×1024; mIoU from confusion
matrices summed over each image set. Every selection (KinD variant, enhancer configuration and epoch,
classifier threshold τ = 84) is made on validation data only; the test split is evaluated once.

## Known differences when reproducing from scratch

* **Twilight test set.** The renderer (`data_tools/tradutional_day_to_night.py`) is the one used in the paper,
  but the resize applied to the day images before rendering was not recorded. `01_prepare_night_test_sets.sh`
  uses the closest recipe found (INTER_AREA to 512×512), which matches brightness and colour but not fine
  texture: with no conditioning it gives Head A / Head B mIoU 0.528 / 0.648 instead of the paper's
  0.519 / 0.636. The KinD-dark test set is reproduced exactly (mean absolute difference 0.012/255). Rendered
  night images cannot be redistributed (RescueNet is CC BY-NC-ND 4.0).
* **KinD outputs.** TensorFlow on CPU gives ±1/255 differences on about 10⁻⁵ of KinD's output pixels between
  runs; mIoU is unaffected to 5 decimals, per-image confusion matrices may differ by a few pixels.
* **Training.** GPU training is not bit-deterministic; a retrained enhancer or classifier gives slightly
  different numbers.



## License

Code: MIT (see `LICENSE`). Third-party code and weights are not included and remain under their authors'
terms (`third_party/README.md`). Weights derived from SegFormer's ImageNet MiT-B2 encoder are subject to the
NVIDIA Source Code License (research / non-commercial).
