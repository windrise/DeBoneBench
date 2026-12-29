#!/usr/bin/env python3
"""Unified evaluation script for single-frame CXR bone suppression benchmark.
Implements exact metric definitions from DeBoneDiT/code/metrics.py & GL-LCM/codes/metrics.py
at 1024x1024 grayscale resolution:
  - BSR (%)   ↑ : Bone Suppression Ratio
  - MSE (1e-3)↓ : Mean Squared Error * 1000
  - PSNR (dB) ↑ : Peak Signal-to-Noise Ratio
  - SSIM (%)  ↑ : Structural Similarity Index Measure * 100
  - LPIPS     ↓ : Learned Perceptual Image Patch Similarity (AlexNet)
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torchvision.transforms as transforms
from skimage.metrics import structural_similarity as ssim

BASE = Path(__file__).resolve().parent.parent
IMG_SIZE = 1024


def compute_metrics(cxr_path: Path, gt_path: Path, bs_path: Path, lpips_fn):
    cxr = cv2.imread(str(cxr_path), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    bs = cv2.imread(str(bs_path), cv2.IMREAD_GRAYSCALE)
    if cxr is None or gt is None or bs is None:
        raise FileNotFoundError(f"Missing image: cxr={cxr_path} gt={gt_path} bs={bs_path}")

    # Resize all to 1024x1024 uint8 first (exact match to DeBoneDiT metrics.py for MSE/PSNR/SSIM/LPIPS)
    gt_u8 = cv2.resize(gt, (IMG_SIZE, IMG_SIZE))
    bs_u8 = cv2.resize(bs, (IMG_SIZE, IMG_SIZE))

    # Float [0, 1]
    gt_f = gt_u8.astype(np.float64) / 255.0
    bs_f = bs_u8.astype(np.float64) / 255.0

    # BSR (matching exact DeBoneDiT/code/metrics.py float64 cv.subtract semantics: no clipping until bias[bias < 0] = 0)
    bone_native = cxr.astype(np.float64) / 255.0 - gt.astype(np.float64) / 255.0
    bone = cv2.resize(bone_native, (IMG_SIZE, IMG_SIZE))
    gt_b = cv2.resize(gt.astype(np.float64) / 255.0, (IMG_SIZE, IMG_SIZE))
    bs_b = cv2.resize(bs.astype(np.float64) / 255.0, (IMG_SIZE, IMG_SIZE))
    bs_shifted = bs_b + np.mean(gt_b - bs_b)
    bias = gt_b - bs_shifted
    bias[bias < 0] = 0.0
    bone_energy = float(np.sum(bone ** 2))
    bsr = (1.0 - float(np.sum(bias ** 2)) / bone_energy) * 100.0 if bone_energy > 0 else 0.0

    # MSE & PSNR
    mse = float(np.mean((gt_f - bs_f) ** 2))
    psnr = 20.0 * math.log10(1.0 / math.sqrt(mse)) if mse > 0 else 100.0

    # SSIM (%)
    ssim_val = float(ssim(gt_f, bs_f, channel_axis=None, data_range=1.0)) * 100.0

    # LPIPS (AlexNet, matching DeBoneDiT/code/metrics.py: ToTensor() -> [0,1]!)
    gt_t = transforms.ToTensor()(gt_u8).unsqueeze(0)
    bs_t = transforms.ToTensor()(bs_u8).unsqueeze(0)
    with torch.no_grad():
        lpips_val = float(lpips_fn(gt_t, bs_t).item())

    return {
        "BSR": bsr,
        "MSE_1e3": mse * 1000.0,
        "PSNR": psnr,
        "SSIM": ssim_val,
        "LPIPS": lpips_val,
    }


def agg(records):
    keys = ["LPIPS", "MSE_1e3", "PSNR", "SSIM", "BSR"]
    out = {"n": len(records)}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def eval_group(cxr_dir: Path, gt_dir: Path, pred_dir: Path, files, lpips_fn):
    per_img = {}
    recs = []
    for f in files:
        p = pred_dir / f
        if not p.exists():
            continue
        m = compute_metrics(cxr_dir / f, gt_dir / f, p, lpips_fn)
        per_img[f] = m
        recs.append(m)
    return {"summary": agg(recs) if recs else None, "per_image": per_img}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--szch_subset", type=Path, default=BASE / "datasets/splits/szch_subset3.txt")
    parser.add_argument("--jsrt_subset", type=Path, default=BASE / "datasets/splits/jsrt_subset3.txt")
    parser.add_argument("--out_json", type=Path, default=BASE / "outputs/benchmark_results.json")
    parser.add_argument("--out_csv", type=Path, default=BASE / "outputs/leaderboard.csv")
    args = parser.parse_args()

    print("[Eval] Loading LPIPS AlexNet...", flush=True)
    lpips_fn = lpips.LPIPS(net="alex").eval()

    szch_cxr = BASE / "datasets/SZCH-X-Rays_testset/CXR"
    szch_gt = BASE / "datasets/SZCH-X-Rays_testset/BS"
    jsrt_cxr = BASE / "datasets/JSRTnew-241/JSRTnew-241/CXR"
    jsrt_gt = BASE / "datasets/JSRTnew-241/JSRTnew-241/BS"

    szch_sub = [l.strip() for l in args.szch_subset.read_text().splitlines() if l.strip()]
    szch_full = [l.strip() for l in (BASE / "datasets/splits/szch_full75.txt").read_text().splitlines() if l.strip()]
    jsrt_sub = [l.strip() for l in args.jsrt_subset.read_text().splitlines() if l.strip()]
    jsrt_full = [l.strip() for l in (BASE / "datasets/splits/jsrt_full241.txt").read_text().splitlines() if l.strip()]

    bsdiff_tag = "DDIM15"
    bsdiff_timing_p = BASE / "outputs/szch/bs_diff/timing.json"
    if not bsdiff_timing_p.exists():
        bsdiff_timing_p = BASE / "outputs/jsrt/bs_diff/timing.json"
    if bsdiff_timing_p.exists():
        try:
            sampler = json.loads(bsdiff_timing_p.read_text()).get("sampler", "")
            if sampler:
                bsdiff_tag = sampler.replace("-", "")
        except Exception:
            pass

    methods_dirs = {
        "Original_CXR": ("CXR", "CXR"),
        "DeBoneDiT": ("debonedit", "debonedit"),
        "GL-LCM_Fusion": ("gl_lcm/Fusion_BS", "gl_lcm/Fusion_BS"),
        "GL-LCM_Global": ("gl_lcm/BS", "gl_lcm/BS"),
        "ResNet-BS": ("resnet_bs", "resnet_bs"),
        f"BS-Diff_{bsdiff_tag}_S1": ("bs_diff/stage1", "bs_diff/stage1"),
        f"BS-Diff_{bsdiff_tag}_S2": ("bs_diff/stage2", "bs_diff/stage2"),
    }

    results = {
        "szch_subset_files": szch_sub,
        "jsrt_subset_files": jsrt_sub,
        "szch": {},
        "jsrt": {},
        "szch_full75": {},
        "jsrt_full241": {},
    }

    for name, (szch_rel, jsrt_rel) in methods_dirs.items():
        s_dir = szch_cxr if name == "Original_CXR" else BASE / "outputs/szch" / szch_rel
        j_dir = jsrt_cxr if name == "Original_CXR" else BASE / "outputs/jsrt" / jsrt_rel
        print(f"[Eval] {name} on SZCH subset (n={len(szch_sub)})...", flush=True)
        results["szch"][name] = eval_group(szch_cxr, szch_gt, s_dir, szch_sub, lpips_fn)
        print(f"[Eval] {name} on JSRT subset (n={len(jsrt_sub)})...", flush=True)
        results["jsrt"][name] = eval_group(jsrt_cxr, jsrt_gt, j_dir, jsrt_sub, lpips_fn)

    # Full-set eval for Original_CXR and ResNet-BS
    for name, (szch_rel, jsrt_rel) in [("Original_CXR", ("CXR", "CXR")), ("ResNet-BS", ("resnet_bs", "resnet_bs"))]:
        s_dir = szch_cxr if name == "Original_CXR" else BASE / "outputs/szch" / szch_rel
        j_dir = jsrt_cxr if name == "Original_CXR" else BASE / "outputs/jsrt" / jsrt_rel
        if all((s_dir / f).exists() for f in szch_full):
            print(f"[Eval] {name} on SZCH full (n={len(szch_full)})...", flush=True)
            results["szch_full75"][name] = eval_group(szch_cxr, szch_gt, s_dir, szch_full, lpips_fn)
        if all((j_dir / f).exists() for f in jsrt_full):
            print(f"[Eval] {name} on JSRT full (n={len(jsrt_full)})...", flush=True)
            results["jsrt_full241"][name] = eval_group(jsrt_cxr, jsrt_gt, j_dir, jsrt_full, lpips_fn)

    # Attach model stats & timing JSONs if present
    model_stats_p = BASE / "outputs/model_stats.json"
    if model_stats_p.exists():
        results["model_stats"] = json.loads(model_stats_p.read_text())

    timings = {}
    for key, p in [
        ("debonedit_szch", BASE / "outputs/szch/debonedit/timing.json"),
        ("debonedit_jsrt", BASE / "outputs/jsrt/debonedit/timing.json"),
        ("gl_lcm_szch", BASE / "outputs/szch/gl_lcm/timing.json"),
        ("gl_lcm_jsrt", BASE / "outputs/jsrt/gl_lcm/timing.json"),
        ("resnet_bs_szch", BASE / "outputs/szch/resnet_bs/timing.json"),
        ("resnet_bs_jsrt", BASE / "outputs/jsrt/resnet_bs/timing.json"),
        ("bs_diff_szch", BASE / "outputs/szch/bs_diff/timing.json"),
        ("bs_diff_jsrt", BASE / "outputs/jsrt/bs_diff/timing.json"),
        ("rpca_unet", BASE / "outputs/rpca_unet/rpca_unet_results.json"),
    ]:
        if p.exists():
            timings[key] = json.loads(p.read_text())
    results["timings"] = timings

    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"[Eval] Saved {args.out_json}")

    # Write clean CSV leaderboard
    with args.out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "Split", "Method", "N", "LPIPS_mean", "LPIPS_std", "MSE_1e3_mean", "MSE_1e3_std", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std", "BSR_mean", "BSR_std"])
        for split_label, ds_name, key in [
            ("subset", "SZCH-X-Rays", "szch"),
            ("subset", "JSRT", "jsrt"),
            ("full75", "SZCH-X-Rays", "szch_full75"),
            ("full241", "JSRT", "jsrt_full241"),
        ]:
            for m_name, m_data in results[key].items():
                s = m_data.get("summary")
                if not s:
                    continue
                w.writerow([
                    ds_name, split_label, m_name, s["n"],
                    f"{s['LPIPS']['mean']:.4f}", f"{s['LPIPS']['std']:.4f}",
                    f"{s['MSE_1e3']['mean']:.4f}", f"{s['MSE_1e3']['std']:.4f}",
                    f"{s['PSNR']['mean']:.3f}", f"{s['PSNR']['std']:.3f}",
                    f"{s['SSIM']['mean']:.3f}", f"{s['SSIM']['std']:.3f}",
                    f"{s['BSR']['mean']:.3f}", f"{s['BSR']['std']:.3f}",
                ])
    print(f"[Eval] Saved {args.out_csv}")

    # Print summary table
    for label, key in [("SZCH-X-Rays (shared subset)", "szch"), ("JSRT (shared subset)", "jsrt"), ("SZCH-X-Rays (full 75)", "szch_full75"), ("JSRT (full 241)", "jsrt_full241")]:
        print(f"\n=== {label} ===")
        print(f"{'Method':22s} {'N':>3s} {'LPIPS↓':>13s} {'MSE(1e-3)↓':>14s} {'PSNR(dB)↑':>13s} {'SSIM(%)↑':>14s} {'BSR(%)↑':>14s}")
        for m_name, m_data in results[key].items():
            s = m_data.get("summary")
            if not s:
                continue
            print(
                f"{m_name:22s} {s['n']:3d} "
                f"{s['LPIPS']['mean']:6.3f}±{s['LPIPS']['std']:.3f} "
                f"{s['MSE_1e3']['mean']:6.3f}±{s['MSE_1e3']['std']:.3f}  "
                f"{s['PSNR']['mean']:6.3f}±{s['PSNR']['std']:.3f} "
                f"{s['SSIM']['mean']:6.3f}±{s['SSIM']['std']:.3f} "
                f"{s['BSR']['mean']:6.3f}±{s['BSR']['std']:.3f}"
            )


if __name__ == "__main__":
    main()
