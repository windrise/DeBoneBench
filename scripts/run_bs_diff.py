#!/usr/bin/env python3
"""Standalone benchmark runner for BS-Diff (Benny0323/BS-Diff, ISBI 2024).
Supports:
  - DDIM-50 accelerated inference (testing prev_sample vs pred_original_sample)
  - Exact 5-step DDPM timing calibration to extrapolate 1000-step DDPM CPU latency
  - Stage 2 AutoencoderKL enhancement (256x256 -> 512x512)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler
from generative.networks.nets import DiffusionModelUNet
from monai.utils import set_determinism
from torchvision import transforms


def preprocess_256(img_path: Path) -> torch.Tensor:
    img = cv2.imread(str(img_path))
    img = cv2.resize(img, (256, 256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])(img)
    return t  # (1, 256, 256)


def load_stage1(ckpt_path: Path, device: torch.device, use_ema: bool = False):
    model = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=2,
        out_channels=2,
        num_res_blocks=3,
        num_channels=[64, 128, 256, 512, 768],
        attention_levels=[False, True, True, True, True],
        num_head_channels=[0, 128, 256, 512, 768],
        transformer_num_layers=3,
    )
    m_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"[BS-Diff] Stage1 keys: {list(m_dict.keys())} use_ema={use_ema}", flush=True)
    model.load_state_dict(m_dict["model"])
    if use_ema and "ema" in m_dict and isinstance(m_dict["ema"], dict) and "shadow_params" in m_dict["ema"]:
        shadow = m_dict["ema"]["shadow_params"]
        with torch.no_grad():
            for p, s in zip(model.parameters(), shadow):
                p.copy_(s)
        print("[BS-Diff] Loaded EMA shadow_params into Stage1 model.", flush=True)
    model.to(device).eval()
    return model


def load_stage2(ckpt_path: Path, device: torch.device):
    ae = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ae, dict):
        from generative.networks.nets import AutoencoderKL

        model = AutoencoderKL(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            num_channels=(128, 256, 384),
            latent_channels=8,
            num_res_blocks=2,
            norm_num_groups=32,
            attention_levels=(False, True, True),
        )
        sd_key = "model" if "model" in ae else ("state_dict" if "state_dict" in ae else None)
        model.load_state_dict(ae[sd_key] if sd_key else ae)
        ae = model
    ae.to(device).eval()
    return ae


def run_stage1_image(model, cxr_t: torch.Tensor, scheduler, step_mode: str, device: torch.device, seed: int, max_steps=None):
    torch.manual_seed(seed)
    noise = torch.randn_like(cxr_t).to(device)
    sample = torch.cat((noise, cxr_t), dim=-3).unsqueeze(0)  # (1, 2, 256, 256)
    timesteps = scheduler.timesteps if max_steps is None else scheduler.timesteps[:max_steps]
    t0 = time.perf_counter()
    for j, t in enumerate(timesteps):
        s_in = scheduler.scale_model_input(sample, t)
        t_tensor = torch.Tensor((t,)).to(device).long()
        residual = model(s_in, timesteps=t_tensor)
        out = scheduler.step(residual, t, sample)
        nxt = out.pred_original_sample if step_mode == "x0" else out.prev_sample
        pred_ch = nxt[:, 0:1]
        sample = torch.cat((pred_ch, cxr_t.unsqueeze(0)), dim=1)
        if max_steps is None and ((j + 1) in (1, 5, 10, 15, 25, 50) or (j + 1) == len(timesteps)):
            print(f"    step {j+1}/{len(timesteps)} elapsed={time.perf_counter()-t0:.2f}s", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    clean = sample[0, 0].cpu().numpy()
    clean_u8 = np.clip((clean * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return clean_u8, elapsed


def run_stage2_image(ae, stage1_u8: np.ndarray, device: torch.device):
    t0 = time.perf_counter()
    inp = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])(stage1_u8)
    inp = inp.unsqueeze(0).to(device)
    recon, _, _ = ae(inp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    arr = recon.squeeze().cpu().numpy()
    arr = np.clip(arr * 0.5 + 0.5, 0.0, 1.0) * 255.0
    arr_512 = cv2.resize(arr, (512, 512)).astype(np.uint8)
    return arr_512, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxr_dir", type=Path, required=True)
    parser.add_argument("--filelist", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    base_dir = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--stage1_ckpt",
        type=Path,
        default=base_dir / "checkpoints/bs_diff/Aug_Final_ctrain.pth",
    )
    parser.add_argument(
        "--stage2_ckpt",
        type=Path,
        default=base_dir / "checkpoints/bs_diff/Aug_Hybrid_autoencoder.pth",
    )
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--step_mode", choices=["prev_sample", "x0"], default="prev_sample")
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--calibrate_ddpm5", action="store_true")
    parser.add_argument("--max_images", type=int, default=0, help="0 means all remaining images")
    parser.add_argument("--timing_json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_determinism(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    out_s1 = args.output_dir / "stage1"
    out_s2 = args.output_dir / "stage2"
    out_s1.mkdir(parents=True, exist_ok=True)
    out_s2.mkdir(parents=True, exist_ok=True)
    args.timing_json.parent.mkdir(parents=True, exist_ok=True)

    per_image = {}
    ddpm_cal = None
    if args.timing_json.exists():
        try:
            old = json.loads(args.timing_json.read_text())
            per_image = old.get("per_image", {})
            ddpm_cal = old.get("ddpm_calibration")
        except Exception:
            pass

    stage1 = load_stage1(args.stage1_ckpt, device, use_ema=args.use_ema)
    stage2 = load_stage2(args.stage2_ckpt, device)
    filenames = [line.strip() for line in args.filelist.read_text().splitlines() if line.strip()]

    processed_now = 0
    with torch.no_grad():
        if args.calibrate_ddpm5 and ddpm_cal is None:
            print("[BS-Diff] Calibrating 5 exact DDPM steps on first image...", flush=True)
            ddpm = DDPMScheduler(
                num_train_timesteps=1000,
                beta_start=0.0015,
                beta_end=0.0205,
                beta_schedule="squaredcos_cap_v2",
            )
            ddpm.set_timesteps(1000)
            cxr0 = preprocess_256(args.cxr_dir / filenames[0]).to(device)
            _ = run_stage1_image(stage1, cxr0, ddpm, "x0", device, args.seed, max_steps=1)
            _, t5 = run_stage1_image(stage1, cxr0, ddpm, "x0", device, args.seed, max_steps=5)
            per_step_s = t5 / 5.0
            ddpm_cal = {
                "steps_measured": 5,
                "elapsed_5_steps_s": t5,
                "per_step_s": per_step_s,
                "extrapolated_1000_steps_s": per_step_s * 1000.0,
            }
            print(f"[BS-Diff] DDPM calibration: {per_step_s:.4f}s/step -> 1000 steps ≈ {per_step_s*1000:.1f}s", flush=True)

        ddim = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0015,
            beta_end=0.0205,
            beta_schedule="squaredcos_cap_v2",
        )
        ddim.set_timesteps(args.steps)

        for idx, fname in enumerate(filenames):
            if fname in per_image and (out_s2 / fname).exists():
                print(f"  [{idx+1}/{len(filenames)}] Skipping already computed {fname}", flush=True)
                continue
            if args.max_images > 0 and processed_now >= args.max_images:
                print(f"  Reached --max_images={args.max_images}, stopping cleanly.", flush=True)
                break
            processed_now += 1

            cxr_t = preprocess_256(args.cxr_dir / fname).to(device)
            s1_u8, s1_s = run_stage1_image(stage1, cxr_t, ddim, args.step_mode, device, args.seed + idx)
            s2_u8, s2_s = run_stage2_image(stage2, s1_u8, device)
            cv2.imwrite(str(out_s1 / fname), s1_u8)
            cv2.imwrite(str(out_s2 / fname), s2_u8)
            rec = {
                "stage1_s": s1_s,
                "stage2_s": s2_s,
                "total_s": s1_s + s2_s,
                "s1_range": [int(s1_u8.min()), int(s1_u8.max())],
                "s2_range": [int(s2_u8.min()), int(s2_u8.max())],
                "s1_mean": float(s1_u8.mean()),
                "s2_mean": float(s2_u8.mean()),
            }
            per_image[fname] = rec
            print(
                f"  [{idx+1}/{len(filenames)}] {fname}: total={rec['total_s']:.2f}s "
                f"(s1={s1_s:.2f}s s2={s2_s:.2f}s) s1_mean={rec['s1_mean']:.1f} s2_mean={rec['s2_mean']:.1f}",
                flush=True,
            )

            times = [per_image[f]["total_s"] for f in filenames if f in per_image]
            summary = {
                "model": "BS-Diff",
                "sampler": f"DDIM-{args.steps}",
                "step_mode": args.step_mode,
                "use_ema": args.use_ema,
                "steps": args.steps,
                "stage1_ckpt": str(args.stage1_ckpt),
                "stage2_ckpt": str(args.stage2_ckpt),
                "device": str(device),
                "threads": args.threads,
                "num_images": len(times),
                "mean_total_s": float(np.mean(times)),
                "std_total_s": float(np.std(times)),
                "mean_stage1_s": float(np.mean([per_image[f]["stage1_s"] for f in filenames if f in per_image])),
                "mean_stage2_s": float(np.mean([per_image[f]["stage2_s"] for f in filenames if f in per_image])),
                "ddpm_calibration": ddpm_cal,
                "per_image": per_image,
            }
            if ddpm_cal:
                summary["extrapolated_ddpm1000_total_s"] = ddpm_cal["extrapolated_1000_steps_s"] + summary["mean_stage2_s"]
            args.timing_json.write_text(json.dumps(summary, indent=2))
            print(f"[BS-Diff] Saved {args.timing_json}", flush=True)


if __name__ == "__main__":
    main()
