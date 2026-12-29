#!/usr/bin/env bash
set -euo pipefail

# Idempotent setup script to fetch upstream repositories, evaluation datasets,
# and pretrained checkpoints required to reproduce DeBoneBench.
#
# Tested upstream commits:
#   DeBoneDiT             @ e6c571b
#   GL-LCM                @ 73cd8a3
#   CXR-bone-suppression  @ 57c5a52
#   BS-Diff               @ e0b0654
#   RPCA-UNet             @ 290f341
#
# Usage:
#   bash scripts/setup_repos_and_data.sh

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$BASE/repos" "$BASE/datasets" "$BASE/checkpoints/debonedit" "$BASE/checkpoints/gl_lcm" "$BASE/checkpoints/bs_diff"

clone_if_missing() {
  local name="$1"
  local url="$2"
  local target="$BASE/repos/$name"
  if [[ -d "$target/.git" ]]; then
    echo "[SKIP] repo $name already exists."
  else
    echo "[CLONE] $name from $url..."
    git clone --depth=1 "$url" "$target"
  fi
}

echo "=== [1/4] Cloning upstream repositories ==="
clone_if_missing "DeBoneDiT" "https://github.com/diaoquesang/DeBoneDiT.git"
clone_if_missing "GL-LCM" "https://github.com/diaoquesang/GL-LCM.git"
clone_if_missing "CXR-bone-suppression" "https://github.com/danielnflam/CXR-bone-suppression.git"
clone_if_missing "BS-Diff" "https://github.com/Benny0323/BS-Diff.git"
clone_if_missing "RPCA-UNet" "https://github.com/Binjie-Qin/RPCA-UNet.git"

echo "=== [2/4] Downloading evaluation datasets ==="
SZCH_ZIP="$BASE/datasets/SZCH-X-Rays_testset.zip"
if [[ ! -d "$BASE/datasets/SZCH-X-Rays_testset/CXR" ]]; then
  if [[ ! -f "$SZCH_ZIP" ]]; then
    echo "[DL] SZCH-X-Rays_testset.zip (Hugging Face)..."
    curl --http1.1 -L --fail --retry 5 --retry-delay 2 -C - \
      "https://huggingface.co/datasets/diaoquesang/SZCH-X-Rays/resolve/main/SZCH-X-Rays_testset.zip" \
      -o "$SZCH_ZIP"
  fi
  echo "[UNZIP] SZCH-X-Rays_testset.zip..."
  unzip -q -o "$SZCH_ZIP" -d "$BASE/datasets"
else
  echo "[SKIP] SZCH-X-Rays_testset already extracted."
fi

JSRT_ZIP="$BASE/datasets/JSRTnew-241.zip"
if [[ ! -d "$BASE/datasets/JSRTnew-241/JSRTnew-241/CXR" ]]; then
  if [[ ! -f "$JSRT_ZIP" ]]; then
    echo "[DL] JSRTnew-241.zip (Google Drive)..."
    gdown --continue "1o-T5l2RKdT5J75eBsqajqAuHPfZnzPhj" -O "$JSRT_ZIP"
  fi
  echo "[UNZIP] JSRTnew-241.zip..."
  unzip -q -o "$JSRT_ZIP" -d "$BASE/datasets/JSRTnew-241"
else
  echo "[SKIP] JSRTnew-241 already extracted."
fi

if [[ ! -d "$BASE/datasets/RPCA_XCA_test/416-21-1" ]]; then
  echo "[UNZIP] RPCA-UNet XCA test sequences..."
  mkdir -p "$BASE/datasets/RPCA_XCA_test"
  for z in "$BASE"/repos/RPCA-UNet/Data_test/rawData_test/*.zip; do
    unzip -q -o "$z" -d "$BASE/datasets/RPCA_XCA_test"
  done
else
  echo "[SKIP] RPCA_XCA_test already extracted."
fi

echo "=== [3/4] Downloading pretrained checkpoints ==="
dl_hf_ckpt() {
  local rel="$1"
  local dst="$BASE/checkpoints/debonedit/$(basename "$rel")"
  if [[ -f "$dst" ]]; then
    echo "[SKIP] $(basename "$dst") already exists."
  else
    echo "[DL] $(basename "$dst")..."
    curl --http1.1 -L --fail --retry 5 --retry-delay 2 -C - \
      "https://huggingface.co/diaoquesang/DeBoneDiT/resolve/main/checkpoints/$rel" \
      -o "$dst"
  fi
}

# DeBoneDiT (SZCH + JSRT)
dl_hf_ckpt "2025-12-26-SZCH-X-Rays-VQGAN1.pth"
dl_hf_ckpt "dit-2000-2025-12-30-S-ema-noise-2000-dl-8c-s1-dep1.pth"
dl_hf_ckpt "2025-11-21-JSRT-VQGAN1.pth"
dl_hf_ckpt "dit-2000-2025-12-21-J-ema-noise-2000-dl-8c-s1-dep1.pth"

# GL-LCM (SZCH + JSRT)
dl_gdrive_ckpt() {
  local fid="$1"
  local name="$2"
  local dst="$BASE/checkpoints/gl_lcm/$name"
  if [[ -f "$dst" ]]; then
    echo "[SKIP] $name already exists."
  else
    echo "[DL] $name (Google Drive)..."
    gdown --continue "$fid" -O "$dst"
  fi
}

dl_gdrive_ckpt "1L6M_2AoOgtPhi1B-klUKFUruyk__-_E-" "2024-12-12-Mask-SZCH-VQGAN.pth"
dl_gdrive_ckpt "1mrFJZ3M7aECe3weZvYF5G-DJYPc16zAi" "masked_lcm-600-2024-12-19-myModel.pth"
dl_gdrive_ckpt "1sJv4iyUGo2NHMUOscWBtON1Rd7jm22QF" "2025-02-04-Mask-JSRT-VQGAN.pth"
dl_gdrive_ckpt "1d1DmdHy84vWHGJs-74pMKRKfY66_4Dmx" "masked_lcm-600JSRT-2025-02-10-myModel.pth"

# BS-Diff (Stage 1 + Stage 2)
if [[ -f "$BASE/checkpoints/bs_diff/Aug_Final_ctrain.pth" && -f "$BASE/checkpoints/bs_diff/Aug_Hybrid_autoencoder.pth" ]]; then
  echo "[SKIP] BS-Diff checkpoints already exist."
else
  echo "[DL] BS-Diff checkpoints folder (Google Drive)..."
  gdown --folder "1cDlXJ7Sh4k05aM_tvzor9_F_TPCeIGMN" -O "$BASE/checkpoints/bs_diff"
fi

echo "=== [4/4] Done ==="
echo "Note: ResNet-BS (trained_network_nonEqualised.tar) and RPCA-UNet (XCA_RPCA-UNet_*.pkl)"
echo "      checkpoints are bundled directly inside repos/."
echo "Next step (GPU full benchmark): bash scripts/run_gpu_full_benchmark.sh"
