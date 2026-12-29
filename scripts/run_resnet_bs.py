#!/usr/bin/env python3
"""Standalone benchmark runner for ResNet-BS (danielnflam/CXR-bone-suppression)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
REPO_DIR = BASE / "repos/CXR-bone-suppression"
sys.path.insert(0, str(REPO_DIR))
import RajaramanModel  # noqa: E402


def load_model(ckpt_path: Path, device: torch.device):
    net = RajaramanModel.ResNet_BS((1, 1, 256, 256))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.to(device).eval()
    meta = {
        "epoch_next": ckpt.get("epoch_next"),
        "reals_shown": ckpt.get("reals_shown"),
    }
    return net, meta


def preprocess(img_path: Path, interp: str) -> torch.Tensor:
    im = Image.open(img_path).convert("L")
    t = TF.to_tensor(im)  # (1, H, W) in [0, 1]
    mode = (
        TF.InterpolationMode.BILINEAR
        if interp == "bilinear"
        else TF.InterpolationMode.NEAREST
    )
    t = TF.resize(t, (256, 256), interpolation=mode)
    return t.unsqueeze(0)  # (1, 1, 256, 256)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxr_dir", type=Path, required=True)
    parser.add_argument("--filelist", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_DIR / "network_intermediate_5.tar",
    )
    parser.add_argument("--interp", choices=["nearest", "bilinear"], default="nearest")
    parser.add_argument("--timing_json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--time_first_n", type=int, default=10)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.timing_json.parent.mkdir(parents=True, exist_ok=True)

    net, meta = load_model(args.ckpt, device)
    filenames = [line.strip() for line in args.filelist.read_text().splitlines() if line.strip()]
    print(
        f"[ResNet-BS] ckpt={args.ckpt.name} meta={meta} interp={args.interp} "
        f"n={len(filenames)} bs={args.batch_size} time_first_n={args.time_first_n} device={device}",
        flush=True,
    )

    # Warmup (exclude from timing)
    with torch.no_grad():
        x_warm = preprocess(args.cxr_dir / filenames[0], args.interp).to(device)
        _ = net(x_warm)
        if device.type == "cuda":
            torch.cuda.synchronize()

    per_image = {}
    times = []
    n_timed = min(args.time_first_n, len(filenames))
    with torch.no_grad():
        # Strictly batch=1 timing on first n_timed images
        for fname in filenames[:n_timed]:
            src = args.cxr_dir / fname
            t0 = time.perf_counter()
            x = preprocess(src, args.interp).to(device)
            t1 = time.perf_counter()
            out = net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            pred = out.squeeze().cpu().numpy()
            pred_u8 = np.clip(pred * 255.0, 0, 255).round().astype(np.uint8)
            cv2.imwrite(str(args.output_dir / fname), pred_u8)
            t3 = time.perf_counter()
            rec = {
                "preprocess_s": t1 - t0,
                "forward_s": t2 - t1,
                "postprocess_save_s": t3 - t2,
                "total_s": t3 - t0,
                "min_u8": int(pred_u8.min()),
                "max_u8": int(pred_u8.max()),
                "mean_u8": float(pred_u8.mean()),
            }
            per_image[fname] = rec
            times.append(rec["total_s"])

        # Process remaining images in batches
        rem = filenames[n_timed:]
        for i in range(0, len(rem), args.batch_size):
            chunk = rem[i : i + args.batch_size]
            xs = torch.cat([preprocess(args.cxr_dir / f, args.interp) for f in chunk], dim=0).to(device)
            outs = net(xs).cpu().numpy()
            for f, pred in zip(chunk, outs):
                pred_u8 = np.clip(pred.squeeze() * 255.0, 0, 255).round().astype(np.uint8)
                cv2.imwrite(str(args.output_dir / f), pred_u8)
            if (i + args.batch_size) % 40 == 0 or (i + len(chunk)) == len(rem):
                print(f"    [ResNet-BS] progress {n_timed + min(i + args.batch_size, len(rem))}/{len(filenames)}", flush=True)

    summary = {
        "model": "ResNet-BS",
        "ckpt": str(args.ckpt),
        "meta": meta,
        "interp": args.interp,
        "device": str(device),
        "threads": args.threads,
        "num_images": len(filenames),
        "num_timed_bs1": n_timed,
        "mean_total_s": float(np.mean(times)),
        "std_total_s": float(np.std(times)),
        "mean_forward_s": float(np.mean([v["forward_s"] for v in per_image.values()])),
        "per_image": per_image,
    }
    args.timing_json.write_text(json.dumps(summary, indent=2))
    print(
        f"[ResNet-BS] Done {len(filenames)} imgs | bs=1 mean total={summary['mean_total_s']*1000:.2f} ms "
        f"(forward={summary['mean_forward_s']*1000:.2f} ms, n={n_timed})",
        flush=True,
    )


if __name__ == "__main__":
    main()
