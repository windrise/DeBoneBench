#!/usr/bin/env python3
"""Standalone benchmark runner for DeBoneDiT (diaoquesang/DeBoneDiT)."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from monai.utils import set_determinism

BASE = Path(__file__).resolve().parent.parent
REPO_CODE = BASE / "repos/DeBoneDiT/code"
sys.path.insert(0, str(REPO_CODE))

from BBDMScheduler import BBDMScheduler  # noqa: E402
from config import config  # noqa: E402
from transform import myTransform  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxr_dir", type=Path, required=True)
    parser.add_argument("--filelist", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dae_ckpt", type=Path, required=True)
    parser.add_argument("--dit_ckpt", type=Path, required=True)
    parser.add_argument("--guidance_w", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--timing_json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_images", type=int, default=0, help="0 means all remaining images")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_determinism(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.timing_json.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[DeBoneDiT] Loading DAE={args.dae_ckpt.name}, DiT={args.dit_ckpt.name} "
        f"w={args.guidance_w} steps={args.steps} device={device} threads={args.threads}",
        flush=True,
    )
    t_load = time.perf_counter()
    model = torch.load(args.dit_ckpt, map_location="cpu", weights_only=False).to(device).eval().requires_grad_(False)
    vqgan = torch.load(args.dae_ckpt, map_location="cpu", weights_only=False).to(device).eval().requires_grad_(False)
    print(f"[DeBoneDiT] Models loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    noise_scheduler = BBDMScheduler(num_train_timesteps=config.num_train_timesteps)
    filenames = [line.strip() for line in args.filelist.read_text().splitlines() if line.strip()]
    skip_uc = abs(args.guidance_w - 1.0) < 1e-8
    nfe_per_step = 1 if skip_uc else 2
    print(f"[DeBoneDiT] n={len(filenames)} skip_uc={skip_uc} (NFE={args.steps * nfe_per_step})", flush=True)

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
            out_path = args.output_dir / fname
            if fname in per_image and out_path.exists():
                print(f"  [{idx+1}/{len(filenames)}] Skipping already computed {fname}", flush=True)
                continue
            if args.max_images > 0 and processed_now >= args.max_images:
                print(f"  Reached --max_images={args.max_images}, stopping cleanly.", flush=True)
                break
            processed_now += 1

            # Reset seed per image for deterministic reproducibility
            torch.manual_seed(args.seed + idx)
            noise_scheduler.set_timesteps(
                args.steps, device=device, original_inference_steps=config.num_train_timesteps
            )

            t0 = time.perf_counter()
            img_bgr = cv2.imread(str(args.cxr_dir / fname))
            cxr = myTransform["testTransform"](img_bgr).unsqueeze(0).to(device).float()
            cxr_latent = vqgan.encode_stage_2_inputs(cxr)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            sample = cxr_latent.clone()
            for j, t in enumerate(noise_scheduler.timesteps):
                t_tensor = torch.Tensor((t,)).to(device).long()
                if skip_uc:
                    sample_cond = torch.cat((sample, cxr_latent), dim=1)
                    residual = model(sample_cond, t_tensor)[:, :4].to(device)
                else:
                    sample_uc = torch.cat((sample, torch.randn_like(cxr_latent)), dim=1)
                    sample_cond = torch.cat((sample, cxr_latent), dim=1)
                    batched_in = torch.cat((sample_uc, sample_cond), dim=0)
                    batched_t = t_tensor.repeat(2)
                    batched_out = model(batched_in, batched_t)[:, :4].to(device)
                    residual_uc, residual = batched_out.chunk(2, dim=0)
                    residual = args.guidance_w * residual + (1.0 - args.guidance_w) * residual_uc

                samples = noise_scheduler.step(residual, t, sample, cxr_latent)
                sample = samples.prev_sample
                if (j + 1) in (1, 10, 25, 50) or (j + 1) == args.steps:
                    print(f"    [{fname}] step {j+1}/{args.steps} elapsed={time.perf_counter()-t1:.2f}s", flush=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            bs = vqgan.decode(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t3 = time.perf_counter()

            bs_np = bs.squeeze().cpu().numpy()
            bs_np = np.clip(bs_np * 0.5 + 0.5, 0.0, 1.0)
            bs_u8 = (bs_np * 255.0).astype(np.uint8)
            cv2.imwrite(str(out_path), bs_u8)

            rec = {
                "encode_s": t1 - t0,
                "denoise_s": t2 - t1,
                "decode_s": t3 - t2,
                "total_s": t3 - t0,
                "nfe": args.steps * nfe_per_step,
                "min_u8": int(bs_u8.min()),
                "max_u8": int(bs_u8.max()),
                "mean_u8": float(bs_u8.mean()),
            }
            per_image[fname] = rec
            print(
                f"  [{idx+1}/{len(filenames)}] {fname}: total={rec['total_s']:.2f}s "
                f"(enc={rec['encode_s']:.2f}s den={rec['denoise_s']:.2f}s dec={rec['decode_s']:.2f}s) "
                f"range=[{rec['min_u8']},{rec['max_u8']}] mean={rec['mean_u8']:.1f}",
                flush=True,
            )

            # Save incrementally after every image
            times = [per_image[f]["total_s"] for f in filenames if f in per_image]
            summary = {
                "model": "DeBoneDiT",
                "dae_ckpt": str(args.dae_ckpt),
                "dit_ckpt": str(args.dit_ckpt),
                "guidance_w": args.guidance_w,
                "skip_uc": skip_uc,
                "steps": args.steps,
                "nfe": args.steps * nfe_per_step,
                "device": str(device),
                "threads": args.threads,
                "num_images": len(times),
                "mean_total_s": float(np.mean(times)),
                "std_total_s": float(np.std(times)),
                "per_image": per_image,
            }
            args.timing_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
