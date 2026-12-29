#!/usr/bin/env python3
"""Standalone benchmark runner for GL-LCM (diaoquesang/GL-LCM, MICCAI 2025)."""
import argparse
import json
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from diffusers import LCMScheduler
from monai.utils import set_determinism

BASE = Path(__file__).resolve().parent.parent
REPO_CODES = BASE / "repos/GL-LCM/codes"
sys.path.insert(0, str(REPO_CODES))

from config import config  # noqa: E402
from transform import myTransform  # noqa: E402


def generate_lung_mask(seg_model, img_path: Path, out_mask_path: Path, out_masked_cxr_path: Path, device: torch.device, thresh: float = 0.2):
    """Matches GL-LCM/codes/lungSegmentation.ipynb & lungs_segmentation/inference.py (device-agnostic)."""
    seg_model.eval()
    image = cv2.imread(str(img_path))
    image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
    aug = A.Compose([A.Resize(512, 512, interpolation=1, p=1)], p=1)
    im_resized = aug(image=image)["image"]
    inp = torch.tensor(np.expand_dims(im_resized.transpose((2, 0, 1)), axis=0), dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = torch.sigmoid(seg_model(inp))[0].cpu().numpy()
    masks = (pred > thresh).astype(np.uint8)
    # Combine left and right lung masks cleanly
    combined = np.logical_or(masks[0] > 0, masks[1] > 0)
    mask_u8 = (combined.astype(np.uint8)) * 255
    mask_1024 = cv2.resize(mask_u8, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    _, mask_bin = cv2.threshold(mask_1024, 127, 255, cv2.THRESH_BINARY)

    # Create masked CXR matching notebook preprocess_image + apply_mask_to_cxr
    cxr_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    cxr_norm = cv2.normalize(cxr_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cxr_1024 = cv2.resize(cxr_norm, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    masked_cxr = cv2.bitwise_and(cxr_1024, cxr_1024, mask=(mask_bin > 128).astype(np.uint8))

    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    out_masked_cxr_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_mask_path), mask_bin)
    cv2.imwrite(str(out_masked_cxr_path), masked_cxr)
    return mask_bin, masked_cxr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxr_dir", type=Path, required=True)
    parser.add_argument("--mask_dir", type=Path, required=True)
    parser.add_argument("--masked_cxr_dir", type=Path, required=True)
    parser.add_argument("--filelist", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--vqgan_ckpt", type=Path, required=True)
    parser.add_argument("--unet_ckpt", type=Path, required=True)
    parser.add_argument("--dataset_type", choices=["szch", "jsrt"], required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--timing_json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all remaining images")
    parser.add_argument("--masks_only", action="store_true", help="Only generate lung masks and exit")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_determinism(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    if args.dataset_type == "szch":
        clip_rate = 0.025
        init_clip_g = 2.0
        init_clip_l = 3.5
    else:
        clip_rate = 0.025
        init_clip_g = 1.7
        init_clip_l = 3.0
    alpha = config.alpha  # 3

    out_global = args.output_dir / "BS"
    out_local = args.output_dir / "Masked_BS"
    out_fusion = args.output_dir / "Fusion_BS"
    for d in (out_global, out_local, out_fusion):
        d.mkdir(parents=True, exist_ok=True)
    args.timing_json.parent.mkdir(parents=True, exist_ok=True)

    filenames = [line.strip() for line in args.filelist.read_text().splitlines() if line.strip()]

    # Step 0: Ensure lung masks & masked CXRs exist for all target files
    missing_masks = [
        f for f in filenames if not (args.mask_dir / f).exists() or not (args.masked_cxr_dir / f).exists()
    ]
    seg_times = {}
    if missing_masks:
        print(f"[GL-LCM] Generating {len(missing_masks)} lung masks with lungs-segmentation resnet34...", flush=True)
        from lungs_segmentation.pre_trained_models import create_model

        seg_model = create_model("resnet34").to(device).eval()
        with torch.no_grad():
            for f in missing_masks:
                ts0 = time.perf_counter()
                generate_lung_mask(
                    seg_model, args.cxr_dir / f, args.mask_dir / f, args.masked_cxr_dir / f, device
                )
                seg_times[f] = time.perf_counter() - ts0
                print(f"    [LungSeg] {f}: {seg_times[f]:.2f}s", flush=True)
        del seg_model
    if args.masks_only:
        print("[GL-LCM] --masks_only complete.", flush=True)
        return

    print(
        f"[GL-LCM] Loading VQGAN={args.vqgan_ckpt.name}, UNet={args.unet_ckpt.name} "
        f"type={args.dataset_type} clip_g={init_clip_g} clip_l={init_clip_l} alpha={alpha} steps={args.steps}",
        flush=True,
    )
    t_load = time.perf_counter()
    model = torch.load(args.unet_ckpt, map_location="cpu", weights_only=False).to(device).eval()
    vqgan = torch.load(args.vqgan_ckpt, map_location="cpu", weights_only=False).to(device).eval()
    print(f"[GL-LCM] Models loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    per_image = {}
    if args.timing_json.exists():
        try:
            old = json.loads(args.timing_json.read_text())
            per_image = old.get("per_image", {})
        except Exception:
            pass

    processed_now = 0
    with torch.no_grad():
        for idx, fname in enumerate(filenames):
            fusion_path = out_fusion / fname
            if fname in per_image and fusion_path.exists():
                print(f"  [{idx+1}/{len(filenames)}] Skipping already computed {fname}", flush=True)
                continue
            if args.max_images > 0 and processed_now >= args.max_images:
                print(f"  Reached --max_images={args.max_images}, stopping cleanly.", flush=True)
                break
            processed_now += 1

            torch.manual_seed(args.seed + idx)
            t0 = time.perf_counter()

            cxr_bgr = cv2.imread(str(args.cxr_dir / fname))
            masked_bgr = cv2.imread(str(args.masked_cxr_dir / fname))
            cxr = myTransform["testTransform"](cxr_bgr).unsqueeze(0).to(device).float()
            masked_cxr = myTransform["testTransform"](masked_bgr).unsqueeze(0).to(device).float()

            cxr_copy = np.squeeze(cxr.cpu().numpy()) * 0.5 + 0.5
            cxr_copy = (cxr_copy * 255).astype(np.int8)

            cxr_lat = vqgan.encode_stage_2_inputs(cxr)
            masked_lat = vqgan.encode_stage_2_inputs(masked_cxr)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            base_sched = LCMScheduler(
                num_train_timesteps=config.num_train_timesteps,
                clip_sample=config.clip_sample,
                clip_sample_range=init_clip_g,
            )
            base_sched.set_timesteps(args.steps)
            timesteps = base_sched.timesteps

            noise = torch.randn_like(cxr_lat).to(device)
            sample = torch.cat((noise, cxr_lat), dim=1)
            masked_sample = torch.cat((noise, masked_lat), dim=1)

            for j, t in enumerate(timesteps):
                t_tensor = torch.Tensor((t,)).to(device).long()
                batched_in = torch.cat((sample, masked_sample), dim=0)
                batched_out = model(batched_in, t_tensor.repeat(2))
                residual, masked_residual = batched_out.chunk(2, dim=0)
                # Fast Approximation LEG matching official batch_lcm_eval.py
                masked_residual = (1 - alpha) * residual + alpha * masked_residual

                sched_g = LCMScheduler(
                    num_train_timesteps=config.num_train_timesteps,
                    clip_sample=config.clip_sample,
                    clip_sample_range=init_clip_g + clip_rate * j,
                )
                sched_g.set_timesteps(args.steps)
                sample = sched_g.step(residual, t, sample).prev_sample

                sched_l = LCMScheduler(
                    num_train_timesteps=config.num_train_timesteps,
                    clip_sample=config.clip_sample,
                    clip_sample_range=init_clip_l + clip_rate * j,
                )
                sched_l.set_timesteps(args.steps)
                masked_sample = sched_l.step(masked_residual, t, masked_sample).prev_sample

                sample = torch.cat((sample[:, :4], cxr_lat), dim=1)
                masked_sample = torch.cat((masked_sample[:, :4], masked_lat), dim=1)

                if (j + 1) in (1, 10, 25, 50) or (j + 1) == args.steps:
                    print(f"    [{fname}] step {j+1}/{args.steps} elapsed={time.perf_counter()-t1:.2f}s", flush=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            mask = cv2.imread(str(args.mask_dir / fname), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            mask[mask < 255] = 0

            bs = np.squeeze(vqgan.decode(sample[:, :4]).cpu().numpy()) * 0.5 + 0.5
            bs[cxr_copy == 0] = 0

            masked_bs = np.squeeze(vqgan.decode(masked_sample[:, :4]).cpu().numpy()) * 0.5 + 0.5
            if np.any(mask > 0):
                masked_bs[mask > 0] = (
                    masked_bs[mask > 0] + np.mean(bs[mask > 0]) - np.mean(masked_bs[mask > 0])
                )
            masked_bs[cxr_copy == 0] = 0
            if device.type == "cuda":
                torch.cuda.synchronize()
            t3 = time.perf_counter()

            bs_u8 = np.clip(bs * 255.0, 0, 255).astype(np.uint8)
            masked_u8 = np.clip(masked_bs * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_global / fname), bs_u8)
            cv2.imwrite(str(out_local / fname), masked_u8)

            # Connected component cleanup + Poisson Fusion matching repo
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i_lbl in range(1, num_labels):
                if stats[i_lbl, cv2.CC_STAT_AREA] < 100:
                    labels[labels == i_lbl] = 0
            mask[labels == 0] = 0

            if np.count_nonzero(mask) == 0:
                print(f"    [WARN] Empty lung mask for {fname}; falling back to global BS.", flush=True)
                fusion_gray = bs_u8
            else:
                br = cv2.boundingRect(mask)
                p = (br[0] + br[2] // 2, br[1] + br[3] // 2)
                src_bgr = cv2.cvtColor(masked_u8, cv2.COLOR_GRAY2BGR)
                dst_bgr = cv2.cvtColor(bs_u8, cv2.COLOR_GRAY2BGR)
                fusion_bgr = cv2.seamlessClone(src_bgr, dst_bgr, mask, p, cv2.MONOCHROME_TRANSFER)
                fusion_gray = cv2.cvtColor(fusion_bgr, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(str(fusion_path), fusion_gray)
            t4 = time.perf_counter()

            seg_s = seg_times.get(fname, 0.0)
            rec = {
                "lung_seg_s": seg_s,
                "encode_s": t1 - t0,
                "denoise_s": t2 - t1,
                "decode_s": t3 - t2,
                "fusion_s": t4 - t3,
                "total_model_s": t4 - t0,
                "total_with_seg_s": (t4 - t0) + seg_s,
                "min_u8": int(fusion_gray.min()),
                "max_u8": int(fusion_gray.max()),
                "mean_u8": float(fusion_gray.mean()),
            }
            per_image[fname] = rec
            print(
                f"  [{idx+1}/{len(filenames)}] {fname}: total={rec['total_model_s']:.2f}s (+seg {seg_s:.2f}s) "
                f"(enc={rec['encode_s']:.2f}s den={rec['denoise_s']:.2f}s dec={rec['decode_s']:.2f}s fus={rec['fusion_s']:.2f}s) "
                f"range=[{rec['min_u8']},{rec['max_u8']}] mean={rec['mean_u8']:.1f}",
                flush=True,
            )

            times = [per_image[f]["total_model_s"] for f in filenames if f in per_image]
            times_seg = [per_image[f]["total_with_seg_s"] for f in filenames if f in per_image]
            summary = {
                "model": "GL-LCM",
                "dataset_type": args.dataset_type,
                "vqgan_ckpt": str(args.vqgan_ckpt),
                "unet_ckpt": str(args.unet_ckpt),
                "steps": args.steps,
                "alpha": alpha,
                "init_clip_g": init_clip_g,
                "init_clip_l": init_clip_l,
                "clip_rate": clip_rate,
                "device": str(device),
                "threads": args.threads,
                "num_images": len(times),
                "mean_total_model_s": float(np.mean(times)),
                "std_total_model_s": float(np.std(times)),
                "mean_total_with_seg_s": float(np.mean(times_seg)),
                "per_image": per_image,
            }
            args.timing_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
