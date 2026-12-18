#!/usr/bin/env bash
# Fetch third-party code and weights from their original repositories, at the exact commits used for the
# paper, and verify them against the SHA-256 of the files we used. Nothing third-party is redistributed here.
#   KinD (zhangyhuaee/KinD @ b7d7fcc)            -> third_party/KinD/ (model.py, utils.py, checkpoint/)
#   Zero-DCE (Li-Chongyi/Zero-DCE @ e0f4adc)     -> third_party/Zero-DCE/ (model.py, Epoch99.pth)
#   Day-Night-Classifier (jayeshsaita @ af46618) -> weights/mbv2_best_model.pth
# KinD's Restoration_net checkpoint is not in its GitHub repository: download it from the links in the KinD
# README (Google Drive / BaiduNetdisk) into third_party/KinD/checkpoint/Restoration_net_train/.
set -euo pipefail
cd "$(dirname "$0")/.."
GH=https://raw.githubusercontent.com
get() {  # url dest sha256
  mkdir -p "$(dirname "$2")"
  [ -f "$2" ] || curl -sSfL -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --quiet - && echo "ok  $2"
}
K=$GH/zhangyhuaee/KinD/b7d7fcca6d70e1fcb588ad6935ec7750e96c7161
curl -sSfL -o third_party/KinD_model.py "$K/model.py"; curl -sSfL -o third_party/KinD_utils.py "$K/utils.py"
mkdir -p third_party/KinD
# upstream files use CRLF line endings; the content is otherwise identical to the files we used
tr -d '\r' < third_party/KinD_model.py > third_party/KinD/model.py; tr -d '\r' < third_party/KinD_utils.py > third_party/KinD/utils.py
rm third_party/KinD_model.py third_party/KinD_utils.py
get $K/checkpoint/decom_net_train/checkpoint third_party/KinD/checkpoint/decom_net_train/checkpoint dd1b025d2e155283f5e300ce95bf6d5b6bc0f7fe010db73daa6975eb896ab9cb
get $K/checkpoint/decom_net_train/model.ckpt.data-00000-of-00001 third_party/KinD/checkpoint/decom_net_train/model.ckpt.data-00000-of-00001 b7dce81f6a2a277ad4771eb21507d1b6fbcd5421123a6eb426d3c9cdc55e7229
get $K/checkpoint/decom_net_train/model.ckpt.index third_party/KinD/checkpoint/decom_net_train/model.ckpt.index fb832e154c94504665a90c8153d05f3f63902c58c8a1578bbbde1f5091c40897
get $K/checkpoint/decom_net_train/model.ckpt.meta third_party/KinD/checkpoint/decom_net_train/model.ckpt.meta 14ca1a3947d452493029a21c1f941f2913bb52d91ebf455060ede3e273f254b8
get $K/checkpoint/illumination_adjust_net_train/checkpoint third_party/KinD/checkpoint/illumination_adjust_net_train/checkpoint dd1b025d2e155283f5e300ce95bf6d5b6bc0f7fe010db73daa6975eb896ab9cb
get $K/checkpoint/illumination_adjust_net_train/model.ckpt.data-00000-of-00001 third_party/KinD/checkpoint/illumination_adjust_net_train/model.ckpt.data-00000-of-00001 444b9566553277aa96254c6827d5456ae46a29ad10ec229843a2123a4c791735
get $K/checkpoint/illumination_adjust_net_train/model.ckpt.index third_party/KinD/checkpoint/illumination_adjust_net_train/model.ckpt.index 315ef66e3a191a38cb2e191cf3277c1cf6a452c39fcd91581adcc06634ff2bae
get $K/checkpoint/illumination_adjust_net_train/model.ckpt.meta third_party/KinD/checkpoint/illumination_adjust_net_train/model.ckpt.meta 5954c86d07d05ee601e1a8d482e594db544072b915baeed5a3f93286cab6b140
R=third_party/KinD/checkpoint/Restoration_net_train
if [ -f "$R/model.ckpt.data-00000-of-00001" ]; then
  sha256sum -c --quiet - <<SUMS && echo "ok  $R"
3b671fce9716cac6826f468520a733b896e934bec494f790869fcba9c2cc8b35  $R/checkpoint
44c1806270ad1563224d3083fc7344a43cf71471d9f023a5fb44bb4a3738f512  $R/model.ckpt.data-00000-of-00001
0b0f43c7056d30a3bc842d6ad8f206af56209d25cd91fe9f2ee378ea743a5891  $R/model.ckpt.index
1c8294ece96290b5ed2a7d4f2426c92070c7164f16a52baddc38c8f5f6d5ce1a  $R/model.ckpt.meta
SUMS
else
  echo "MANUAL STEP: put KinD's Restoration_net_train checkpoint (4 files) in $R/ (see third_party/README.md)"
fi
Z=$GH/Li-Chongyi/Zero-DCE/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code
get $Z/model.py third_party/Zero-DCE/model.py 8adcc8b73b5bfdb1b6e5a16e672c59a7f8f664ee21aafc3eea44bb316d4b97f8
get $Z/snapshots/Epoch99.pth third_party/Zero-DCE/Epoch99.pth a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612
get $GH/jayeshsaita/Day-Night-Classifier/af46618469b8399ee95dae8e40edd3fd9a5e6f76/models/mbv2_best_model.pth \
    weights/mbv2_best_model.pth 79f6f6d174e5a56b0c4085fac6dc41905b76b1686f3a23438d9128ea07022eaf
