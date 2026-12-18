# Third-party code and weights

None of the following is redistributed in this repository: their upstream repositories declare no license,
so all rights remain with their authors. `scripts/00_fetch_third_party.sh` downloads them from the original
repositories at the commits we used and checks their SHA-256.

| component | upstream | commit | used for | fetched to |
|---|---|---|---|---|
| KinD (Zhang et al., ACM MM 2019) | https://github.com/zhangyhuaee/KinD | b7d7fcc | KinD baseline, rendering the KinD-dark night sets | `third_party/KinD/` (`model.py`, `utils.py`, `checkpoint/`) |
| Zero-DCE (Guo et al., CVPR 2020) | https://github.com/Li-Chongyi/Zero-DCE | e0f4adc | pretrained Zero-DCE baseline | `third_party/Zero-DCE/` (`model.py`, `Epoch99.pth`) |
| Day-Night-Classifier | https://github.com/jayeshsaita/Day-Night-Classifier | af46618 | off-the-shelf MobileNetV2 day/night baseline | `weights/mbv2_best_model.pth` |

**Manual step (KinD).** The Restoration-net checkpoint of KinD is not in its GitHub repository. Download the
pre-trained checkpoints from the links in the KinD README (Google Drive or BaiduNetdisk) and copy the
`Restoration_net_train` folder (4 files) into `third_party/KinD/checkpoint/`. The fetch script then verifies
it.

KinD runs through `experiments/sweep/kind_stage.py`, which uses KinD's own `model.py` / `utils.py` unchanged
and reproduces KinD's `evaluate.py` computation with a cached, ratio-independent decomposition. Our own code
(`Day-Night-Classifier/evaluate_folders.py`, `experiments/enhancer/enhancer.py`) only wraps these components.
The task-trained enhancer reuses the Zero-DCE *architecture* (curve estimation), re-implemented in
`experiments/enhancer/enhancer.py`; it does not use Zero-DCE's code or weights.
