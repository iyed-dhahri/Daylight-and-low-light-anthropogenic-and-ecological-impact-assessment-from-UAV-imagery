### Operators (luminance rule, gated), Head A / Head B mIoU

| operator | day | night_synt | night_kind | all nights | all images |
|---|---|---|---|---|---|
| none | 0.763 / 0.871 | 0.519 / 0.636 | 0.607 / 0.777 | 0.564 / 0.707 | 0.628 / 0.762 |
| kind3 | 0.763 / 0.871 | 0.452 / 0.599 | 0.585 / 0.747 | 0.519 / 0.672 | 0.597 / 0.737 |
| zdce | 0.763 / 0.871 | 0.455 / 0.585 | 0.663 / 0.806 | 0.561 / 0.695 | 0.627 / 0.754 |
| enh | 0.763 / 0.871 | 0.522 / 0.699 | 0.603 / 0.785 | 0.562 / 0.742 | 0.626 / 0.784 |
| old | 0.759 / 0.867 | 0.513 / 0.635 | 0.586 / 0.750 | 0.550 / 0.694 | 0.618 / 0.751 |

### Paired-bootstrap Δ (mIoU points) [95% CI]; * = CI excludes 0

| comparison | head | day | night_synt | night_kind | all nights | all images |
|---|---|---|---|---|---|---|
| kind3 − none | A | +0.0 [+0.0, +0.0] | -6.7 [-8.2, -5.2] * | -2.2 [-4.2, -0.3] * | -4.5 [-5.7, -3.3] * | -3.1 [-4.0, -2.2] * |
| kind3 − none | B | +0.0 [+0.0, +0.0] | -3.7 [-5.0, -2.4] * | -3.0 [-4.0, -2.0] * | -3.4 [-4.2, -2.7] * | -2.5 [-3.1, -2.0] * |
| zdce − none | A | +0.0 [+0.0, +0.0] | -6.4 [-7.9, -4.9] * | +5.5 [+3.8, +7.3] * | -0.3 [-1.6, +0.9] | -0.1 [-1.0, +0.7] |
| zdce − none | B | +0.0 [+0.0, +0.0] | -5.0 [-5.9, -4.2] * | +2.8 [+2.1, +3.6] * | -1.1 [-1.8, -0.5] * | -0.8 [-1.3, -0.4] * |
| enh − none | A | +0.0 [+0.0, +0.0] | +0.4 [-1.2, +2.0] | -0.5 [-1.7, +0.8] | -0.2 [-1.2, +0.8] | -0.2 [-0.9, +0.5] |
| enh − none | B | +0.0 [+0.0, +0.0] | +6.3 [+5.3, +7.4] * | +0.8 [-0.1, +1.7] | +3.5 [+2.7, +4.2] * | +2.2 [+1.8, +2.7] * |
| old − none | A | -0.4 [-0.7, -0.1] * | -0.6 [-1.0, -0.1] * | -2.2 [-4.1, -0.4] * | -1.3 [-2.3, -0.5] * | -1.0 [-1.7, -0.4] * |
| old − none | B | -0.4 [-0.7, -0.1] * | -0.1 [-0.4, +0.2] | -2.7 [-3.7, -1.8] * | -1.3 [-1.8, -0.8] * | -1.1 [-1.5, -0.7] * |
| enh − zdce | A | +0.0 [+0.0, +0.0] | +6.7 [+4.8, +8.7] * | -6.0 [-7.9, -4.1] * | +0.2 [-1.3, +1.7] | -0.1 [-1.0, +0.9] |
| enh − zdce | B | +0.0 [+0.0, +0.0] | +11.4 [+10.0, +12.6] * | -2.0 [-2.9, -1.2] * | +4.6 [+3.7, +5.6] * | +3.1 [+2.4, +3.7] * |
| enh − kind3 | A | +0.0 [+0.0, +0.0] | +7.0 [+5.4, +8.7] * | +1.7 [-0.3, +3.9] | +4.4 [+3.0, +5.6] * | +2.9 [+2.0, +3.9] * |
| enh − kind3 | B | +0.0 [+0.0, +0.0] | +10.1 [+8.9, +11.2] * | +3.8 [+2.9, +4.7] * | +6.9 [+6.1, +7.7] * | +4.8 [+4.2, +5.3] * |

### Per-class IoU

| row | background | building-intact | building-damaged | road | water | tree | natural | anthropogenic |
|---|---|---|---|---|---|---|---|---|
| Day, none | 0.823 | 0.671 | 0.691 | 0.761 | 0.817 | 0.815 | 0.950 | 0.792 |
| All nights, none | 0.703 | 0.439 | 0.364 | 0.473 | 0.735 | 0.670 | 0.894 | 0.519 |
| All nights, Zero-DCE | 0.697 | 0.426 | 0.390 | 0.498 | 0.666 | 0.686 | 0.889 | 0.501 |
| All nights, Ours | 0.681 | 0.469 | 0.411 | 0.521 | 0.706 | 0.586 | 0.903 | 0.581 |

### Classifiers (test)

| set | off-the-shelf acc / err | luminance acc / err | fine-tuned acc / err |
|---|---|---|---|
| day | 0.969 / 0.031 | 1.000 / 0.000 | 1.000 / 0.000 |
| night_synt | 0.116 / 0.884 | 1.000 / 0.000 | 1.000 / 0.000 |
| night_kind | 0.860 / 0.140 | 1.000 / 0.000 | 1.000 / 0.000 |
| night_all | 0.488 / 0.512 | 1.000 / 0.000 | 1.000 / 0.000 |
(err = false-night rate on day, false-day rate on night sets)

### Cost

| stage | params (M) | H200 (ms) | CPU (ms) |
|---|---|---|---|
| Luminance classifier | -- | N/A (CPU op) | 1.4 ± 0.1 |
| Task-trained enhancer (Ours) | 0.08 | 5.2 ± 0.0 | 651.9 ± 167.3 |
| Zero-DCE (pretrained) | 0.08 | 5.4 ± 0.2 | 535.5 ± 122.8 |
| KinD ($\rho=3$) | 8.02 | N/A | 265.1 ± 5.9 |
| AnthropEco-Net (encoder + Head A + Head B) | 24.72 | 20.0 ± 0.3 | 2519.6 ± 658.4 |
| Ecological experts + fusion$^\dagger$ | 22.36 | 167.9 ± 258.0 | 2786.5 ± 784.4 |
| Full new pipeline (classifier + Ours + AnthropEco-Net) | 24.80 | 27.1 ± 0.3 | 3123.9 ± 697.9 |

### Resize control

| set | none | resize only | KinD ρ=3 |
|---|---|---|---|
| night_synt | 0.519 / 0.636 | 0.489 / 0.606 | 0.452 / 0.599 |
| night_kind | 0.607 / 0.777 | 0.556 / 0.716 | 0.585 / 0.747 |

### Ecological gates (IoU with the day prediction)

| set | operator | water | natural |
|---|---|---|---|
| night_synt | none | 0.741 | 0.886 |
| night_synt | kind3 | 0.636 | 0.859 |
| night_synt | zdce | 0.613 | 0.867 |
| night_synt | enh | 0.693 | 0.899 |
| night_kind | none | 0.784 | 0.936 |
| night_kind | kind3 | 0.709 | 0.916 |
| night_kind | zdce | 0.799 | 0.946 |
| night_kind | enh | 0.732 | 0.936 |

### Checks

- day: luminance gating == oracle: True
- day: final luminance decisions == classifier run: True
- night_synt: luminance gating == oracle: True
- night_synt: final luminance decisions == classifier run: True
- night_kind: luminance gating == oracle: True
- night_kind: final luminance decisions == classifier run: True
- none/day: gated == oracle (matrices): True
- none/night_synt: gated == oracle (matrices): True
- none/night_kind: gated == oracle (matrices): True
- kind3/day: gated == oracle (matrices): True
- kind3/night_synt: gated == oracle (matrices): True
- kind3/night_kind: gated == oracle (matrices): True
- zdce/day: gated == oracle (matrices): True
- zdce/night_synt: gated == oracle (matrices): True
- zdce/night_kind: gated == oracle (matrices): True
- enh/day: gated == oracle (matrices): True
- enh/night_synt: gated == oracle (matrices): True
- enh/night_kind: gated == oracle (matrices): True

### Differences vs earlier reports

| source | quantity | earlier | now |
|---|---|---|---|
| ../enhancer/RESULTS.md | enh - none, night_synt, Head A | +0.4 [-1.1, +1.9] | +0.4 [-1.2, +2.0] |
| ../enhancer/RESULTS.md | enh - none, night_synt, Head B | +6.3 [+5.3, +7.3] | +6.3 [+5.3, +7.4] |
| ../enhancer/RESULTS.md | kind3 - none, night_synt, Head A | -6.7 [-8.3, -5.1] | -6.7 [-8.2, -5.2] |
| ../enhancer/RESULTS.md | kind3 - none, night_synt, Head B | -3.7 [-4.9, -2.4] | -3.7 [-5.0, -2.4] |
| ../enhancer/RESULTS.md | enh - none, night_kind, Head A | -0.5 [-1.8, +0.8] | -0.5 [-1.7, +0.8] |
| ../enhancer/RESULTS.md | zdce - none, night_kind, Head A | +5.5 [+3.8, +7.2] | +5.5 [+3.8, +7.3] |
