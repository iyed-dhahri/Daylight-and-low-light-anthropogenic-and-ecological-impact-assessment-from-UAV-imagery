# Weights

**No model weights are distributed with this repository.** Place the files below in this folder (or point the
environment variable `TETCI_WEIGHTS` to another folder). The SHA-256 values are those of the files used for
every number in the paper, so a retrained or obtained copy can be checked with `sha256sum -c`.

| file | what | how to obtain | SHA-256 of the paper's file |
|---|---|---|---|
| `best_segformer.pth` | AnthropEco-Net (SegFormer MiT-B2, Head A + Head B), frozen throughout the paper | train with `AnthopecoNet/anthropeco_train.py --arch segformer` (default flags); not publicly distributed | `802949af80e0e1f32d8380fdc7713b73731212450eaa5453d429ddf823675d0f` |
| `eco_cls2_best.pth` | ecological patch classifier (ecological map, Fig. C) | not publicly distributed; only needed for the ecological-map / turbidity figures | `ff307f5cc4b0776e7c4e87d204a26b8e59eba32269d647f252396efdeb5cbb12` |
| `turbidity_best.pth` | turbidity classifier (exploratory, Figs. C and D) | not publicly distributed; only needed for the turbidity figures | `2d9927604cebcda6021a9e72576bfb9f4a9ea533ee477f3dbc36cf74b4d3a9a0` |
| `mbv2_best_model.pth` | off-the-shelf day/night MobileNetV2 (baseline classifier) | `scripts/00_fetch_third_party.sh` (from jayeshsaita/Day-Night-Classifier) | `79f6f6d174e5a56b0c4085fac6dc41905b76b1686f3a23438d9128ea07022eaf` |

Weights produced by the scripts themselves (saved under `experiments/enhancer/runs/`, not here):

| file | what | how to obtain | SHA-256 of the paper's file |
|---|---|---|---|
| `experiments/enhancer/runs/kd0_tv10/best.pt` | task-trained enhancer (DCE-Net, 79,416 parameters), selected configuration, epoch 14 | `scripts/03_train_enhancer.sh` | `318b08079c5e8d26ca4e2ba77fb39f6df3fed55ec614830721fdc5e504f883f7` |
| `experiments/enhancer/runs/classifier/best.pt` | fine-tuned aerial MobileNetV2 (classifier comparison only) | `scripts/04_classifiers.sh` | `ffd41e4de35a55d86d8acc903c9d9f0e596a1b267e0eb614b60c8ebe07a70103` |

GPU training is not bit-deterministic, so a retrained enhancer or classifier will have a different hash and
slightly different numbers. AnthropEco-Net's encoder is initialised from the ImageNet MiT-B2 weights of
SegFormer (NVIDIA Source Code License, research / non-commercial use), which also applies to weights derived
from it.
