#!/usr/bin/env bash
set -euo pipefail

# One-command GPU full benchmark runner for all 5 open-source Debone methods.
# Usage: bash scripts/run_gpu_full_benchmark.sh
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$BASE/.venv/bin/python" ]]; then
  PY="$BASE/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
DEVICE="${DEVICE:-cuda}"

echo "=== [1/5] ResNet-BS (full 75 SZCH + full 241 JSRT) ==="
"$PY" "$BASE/scripts/run_resnet_bs.py" \
  --cxr_dir "$BASE/datasets/SZCH-X-Rays_testset/CXR" \
  --filelist "$BASE/datasets/splits/szch_full75.txt" \
  --output_dir "$BASE/outputs_gpu/szch/resnet_bs" \
  --ckpt "$BASE/repos/CXR-bone-suppression/trained_network_nonEqualised.tar" \
  --interp bilinear \
  --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/szch/resnet_bs/timing.json"

"$PY" "$BASE/scripts/run_resnet_bs.py" \
  --cxr_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/CXR" \
  --filelist "$BASE/datasets/splits/jsrt_full241.txt" \
  --output_dir "$BASE/outputs_gpu/jsrt/resnet_bs" \
  --ckpt "$BASE/repos/CXR-bone-suppression/trained_network_nonEqualised.tar" \
  --interp bilinear \
  --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/jsrt/resnet_bs/timing.json"

echo "=== [2/5] DeBoneDiT (full 75 SZCH + full 241 JSRT) ==="
"$PY" "$BASE/scripts/run_debonedit.py" \
  --cxr_dir "$BASE/datasets/SZCH-X-Rays_testset/CXR" \
  --filelist "$BASE/datasets/splits/szch_full75.txt" \
  --output_dir "$BASE/outputs_gpu/szch/debonedit" \
  --dae_ckpt "$BASE/checkpoints/debonedit/2025-12-26-SZCH-X-Rays-VQGAN1.pth" \
  --dit_ckpt "$BASE/checkpoints/debonedit/dit-2000-2025-12-30-S-ema-noise-2000-dl-8c-s1-dep1.pth" \
  --guidance_w 1.5 --steps 50 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/szch/debonedit/timing.json"

"$PY" "$BASE/scripts/run_debonedit.py" \
  --cxr_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/CXR" \
  --filelist "$BASE/datasets/splits/jsrt_full241.txt" \
  --output_dir "$BASE/outputs_gpu/jsrt/debonedit" \
  --dae_ckpt "$BASE/checkpoints/debonedit/2025-11-21-JSRT-VQGAN1.pth" \
  --dit_ckpt "$BASE/checkpoints/debonedit/dit-2000-2025-12-21-J-ema-noise-2000-dl-8c-s1-dep1.pth" \
  --guidance_w 1.0 --steps 50 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/jsrt/debonedit/timing.json"

echo "=== [3/5] GL-LCM (full 75 SZCH + full 241 JSRT) ==="
"$PY" "$BASE/scripts/run_gl_lcm.py" \
  --cxr_dir "$BASE/datasets/SZCH-X-Rays_testset/CXR" \
  --mask_dir "$BASE/datasets/SZCH-X-Rays_testset/Mask" \
  --masked_cxr_dir "$BASE/datasets/SZCH-X-Rays_testset/Masked_CXR" \
  --filelist "$BASE/datasets/splits/szch_full75.txt" \
  --output_dir "$BASE/outputs_gpu/szch/gl_lcm" \
  --vqgan_ckpt "$BASE/checkpoints/gl_lcm/2024-12-12-Mask-SZCH-VQGAN.pth" \
  --unet_ckpt "$BASE/checkpoints/gl_lcm/masked_lcm-600-2024-12-19-myModel.pth" \
  --dataset_type szch --steps 50 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/szch/gl_lcm/timing.json"

"$PY" "$BASE/scripts/run_gl_lcm.py" \
  --cxr_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/CXR" \
  --mask_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/Mask" \
  --masked_cxr_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/Masked_CXR" \
  --filelist "$BASE/datasets/splits/jsrt_full241.txt" \
  --output_dir "$BASE/outputs_gpu/jsrt/gl_lcm" \
  --vqgan_ckpt "$BASE/checkpoints/gl_lcm/2025-02-04-Mask-JSRT-VQGAN.pth" \
  --unet_ckpt "$BASE/checkpoints/gl_lcm/masked_lcm-600JSRT-2025-02-10-myModel.pth" \
  --dataset_type jsrt --steps 50 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/jsrt/gl_lcm/timing.json"

echo "=== [4/5] BS-Diff (DDIM-50, step_mode=x0, full 75 SZCH + full 241 JSRT) ==="
"$PY" "$BASE/scripts/run_bs_diff.py" \
  --cxr_dir "$BASE/datasets/SZCH-X-Rays_testset/CXR" \
  --filelist "$BASE/datasets/splits/szch_full75.txt" \
  --output_dir "$BASE/outputs_gpu/szch/bs_diff" \
  --steps 50 --step_mode x0 --calibrate_ddpm5 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/szch/bs_diff/timing.json"

"$PY" "$BASE/scripts/run_bs_diff.py" \
  --cxr_dir "$BASE/datasets/JSRTnew-241/JSRTnew-241/CXR" \
  --filelist "$BASE/datasets/splits/jsrt_full241.txt" \
  --output_dir "$BASE/outputs_gpu/jsrt/bs_diff" \
  --steps 50 --step_mode x0 --device "$DEVICE" \
  --timing_json "$BASE/outputs_gpu/jsrt/bs_diff/timing.json"

echo "=== [5/5] RPCA-UNet (all 4 XCA sequences) ==="
"$PY" "$BASE/scripts/run_rpca_unet.py" --device "$DEVICE" --output_root "$BASE/outputs_gpu/rpca_unet"

echo "=== Unified Evaluation ==="
"$PY" "$BASE/scripts/evaluate_all.py" \
  --szch_subset "$BASE/datasets/splits/szch_full75.txt" \
  --jsrt_subset "$BASE/datasets/splits/jsrt_full241.txt" \
  --out_json "$BASE/outputs_gpu/benchmark_results.json" \
  --out_csv "$BASE/outputs_gpu/leaderboard.csv"
