#!/usr/bin/env python3
"""RPCA-UNet v2 resumable CPU runner with reflect padding, 2D Hann blending, and tail-window overlap.

Key fixes vs historical v1 (scripts/run_rpca_unet.py):
  - Supports isolated author batch-stats mode (track_running_stats=False, no permanent buffer mutation)
    as well as eval_running_stats and author_batch_stats_normD, selected strictly from BN ablation.
  - Reflect padding (pad=16 -> 544x544, 16x16=256 patches of 64x64x20, stride=32) eliminates
    boundary artifacts and 32px grid discontinuities.
  - Normalized 2D raised-cosine/Hann blending (0.15 + 0.85 * outer(hann(64), hann(64))).
  - Row-band checkpointing so every CPU command completes cleanly inside timeout limits.
  - Temporal overlap blending helper for tail window (N-20..N-1) so frames are counted once.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR / "xca_v2/src"))
from xca_io import OUT_ROOT, load_sequence  # noqa: E402

REPO_DIR = BASE_DIR / "repos/RPCA-UNet"
CKPT_PATH = REPO_DIR / "Results/XCA_RPCA-UNet_Model_al0.40_Tr12000_epoch50_lr1.00e-04.pkl"
RPCA_V2_DIR = OUT_ROOT / "rpca_v2"

PAD = 16
PATCH = 64
STRIDE = 32
PADDED_SIZE = 512 + 2 * PAD  # 544
N_GRID = (PADDED_SIZE - PATCH) // STRIDE + 1  # 16
WIN_LEN = 20


def build_hann2d(patch: int = PATCH, floor: float = 0.15) -> np.ndarray:
    h1d = floor + (1.0 - floor) * np.hanning(patch).astype(np.float32)
    return np.outer(h1d, h1d).astype(np.float32)


def sha256_sd(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run_row_band(seq: str, start_frame: int, row_start: int, row_end: int, bn_mode: str, save_tag: str, threads: int):
    torch.set_num_threads(threads)
    data = load_sequence(seq)
    T = data["num_frames"]
    end_frame = start_frame + WIN_LEN
    if start_frame < 0 or end_frame > T:
        raise ValueError(f"Window [{start_frame}, {end_frame}) out of bounds for {seq} (T={T})")
    if not (0 <= row_start < row_end <= N_GRID):
        raise ValueError(f"Invalid row range [{row_start}, {row_end}) for N_GRID={N_GRID}")

    ori_win = data["ori"][start_frame:end_frame].astype(np.float32) / 255.0  # (20, 512, 512)
    # Reflect pad spatial dimensions only: (20, 544, 544)
    ori_pad = np.pad(ori_win, ((0, 0), (PAD, PAD), (PAD, PAD)), mode="reflect")
    w2d = build_hann2d(PATCH, floor=0.15)[:, :, None]  # (64, 64, 1)

    sys.path.insert(0, str(REPO_DIR))
    from classes.Dataset import Converter
    from network.RPCAUNet import RPCAUNet

    ckpt_sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    sha_before = sha256_sd(ckpt_sd)
    sd_copy = {k: v.clone() for k, v in ckpt_sd.items()}
    params_net = {"layers": 4, "kernel": [(5, 1)] * 2 + [(3, 1)] * 2, "coef_L": 0.4, "coef_S": 1.8, "CalInGPU": False}
    net = RPCAUNet(params_net)
    net.load_state_dict(sd_copy)
    for p in net.parameters():
        p.requires_grad_(False)

    if bn_mode == "eval_running_stats":
        net.eval()
    elif bn_mode in ("author_batch_stats", "author_batch_stats_normD"):
        net.train()
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
    else:
        raise ValueError(f"Unknown bn_mode: {bn_mode}")

    conter = Converter()
    formout = {"pres": "concat", "shape": (PATCH, PATCH, WIN_LEN)}

    acc_L = np.zeros((PADDED_SIZE, PADDED_SIZE, WIN_LEN), dtype=np.float32)
    acc_S = np.zeros((PADDED_SIZE, PADDED_SIZE, WIN_LEN), dtype=np.float32)
    acc_W = np.zeros((PADDED_SIZE, PADDED_SIZE, 1), dtype=np.float32)

    parts_dir = RPCA_V2_DIR / "parts" / save_tag
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_path = parts_dir / f"r{row_start:02d}_{row_end:02d}.npz"
    if part_path.exists():
        print(f"[SKIP] {part_path} already exists.", flush=True)
        return

    t0 = time.perf_counter()
    n_done = 0
    total_patches = (row_end - row_start) * N_GRID
    with torch.no_grad():
        for ry in range(row_start, row_end):
            y0 = ry * STRIDE
            for rx in range(N_GRID):
                x0 = rx * STRIDE
                patch = np.transpose(ori_pad[:, y0 : y0 + PATCH, x0 : x0 + PATCH], (1, 2, 0)).copy()
                scale = 1.0
                if bn_mode == "author_batch_stats_normD":
                    mx = float(np.max(np.abs(patch)))
                    scale = mx if mx > 0 else 1.0
                    patch = patch / scale
                t_in = torch.from_numpy(patch.astype(np.float32))
                outL, outS = net(t_in)
                outL_np, outS_np = conter.torch2np([outL, outS], [formout, formout])
                outL_np = outL_np.astype(np.float32) * scale
                outS_np = outS_np.astype(np.float32) * scale
                acc_L[y0 : y0 + PATCH, x0 : x0 + PATCH, :] += w2d * outL_np
                acc_S[y0 : y0 + PATCH, x0 : x0 + PATCH, :] += w2d * outS_np
                acc_W[y0 : y0 + PATCH, x0 : x0 + PATCH, :] += w2d
                n_done += 1
            if (ry - row_start + 1) % 2 == 0 or ry == row_end - 1:
                print(
                    f"[{save_tag}] row {ry+1}/{row_end} ({n_done}/{total_patches}) elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    sha_after = sha256_sd(ckpt_sd)
    assert sha_before == sha_after, "Checkpoint mutated!"

    # Save cropped band [y_min:y_max, :]? Keep full padded accumulator cropped to 512x512 in float16/float32 for exact weighted sum!
    # Wait: only rows touched are non-zero in acc_W, so slice y span cleanly to keep files compact.
    y_slice_0 = row_start * STRIDE
    y_slice_1 = (row_end - 1) * STRIDE + PATCH
    np.savez_compressed(
        part_path,
        acc_L=acc_L[y_slice_0:y_slice_1, :, :].astype(np.float16),
        acc_S=acc_S[y_slice_0:y_slice_1, :, :].astype(np.float16),
        acc_W=acc_W[y_slice_0:y_slice_1, :, :].astype(np.float32),
        y_slice_0=np.int32(y_slice_0),
        y_slice_1=np.int32(y_slice_1),
        elapsed_s=np.float64(elapsed),
        bn_mode=bn_mode,
        seq=seq,
        start_frame=np.int32(start_frame),
        end_frame=np.int32(end_frame),
        n_patches=np.int32(n_done),
        threads=np.int32(threads),
    )
    print(f"[SAVED] {part_path} ({n_done} patches in {elapsed:.1f}s, threads={threads})", flush=True)


def merge_parts(save_tag: str, seq: str, start_frame: int, bn_mode: str):
    parts_dir = RPCA_V2_DIR / "parts" / save_tag
    part_files = sorted(parts_dir.glob("r*.npz"))
    if not part_files:
        raise FileNotFoundError(f"No part files in {parts_dir}")

    acc_L = np.zeros((PADDED_SIZE, PADDED_SIZE, WIN_LEN), dtype=np.float32)
    acc_S = np.zeros((PADDED_SIZE, PADDED_SIZE, WIN_LEN), dtype=np.float32)
    acc_W = np.zeros((PADDED_SIZE, PADDED_SIZE, 1), dtype=np.float32)
    total_s = 0.0
    total_patches = 0
    threads_list = []
    for pf in part_files:
        d = np.load(pf, allow_pickle=False)
        y0, y1 = int(d["y_slice_0"]), int(d["y_slice_1"])
        acc_L[y0:y1, :, :] += d["acc_L"].astype(np.float32)
        acc_S[y0:y1, :, :] += d["acc_S"].astype(np.float32)
        acc_W[y0:y1, :, :] += d["acc_W"].astype(np.float32)
        total_s += float(d["elapsed_s"])
        total_patches += int(d["n_patches"])
        if "threads" in d:
            threads_list.append(int(d["threads"]))

    assert total_patches == N_GRID * N_GRID, f"Expected {N_GRID*N_GRID} patches, got {total_patches}"
    assert float(acc_W[PAD : 512 + PAD, PAD : 512 + PAD, 0].min()) > 0.0, "Zero weight detected inside 512x512!"

    full_L = (acc_L / np.maximum(acc_W, 1e-8))[PAD : 512 + PAD, PAD : 512 + PAD, :]  # (512,512,20)
    full_S = (acc_S / np.maximum(acc_W, 1e-8))[PAD : 512 + PAD, PAD : 512 + PAD, :]
    # Transpose to (T, 512, 512)
    bg_est = np.clip(np.transpose(full_L, (2, 0, 1)) * 255.0, 0.0, 255.0).astype(np.float32)
    raw_S_255 = (np.transpose(full_S, (2, 0, 1)) * 255.0).astype(np.float32)

    data = load_sequence(seq)
    ori_f = data["ori"][start_frame : start_frame + WIN_LEN].astype(np.float32)
    # Continuous signed residual from background estimate (matches Goal A convention: bg_est - ori)
    signed_res = bg_est - ori_f
    # Also save S-based continuous output (positive S = dark vessel residual per repo polarity)
    vessel_cont_from_bg = np.clip(signed_res, 0.0, 255.0)
    vessel_cont_from_S = np.clip(raw_S_255, 0.0, 255.0)

    out_dir = RPCA_V2_DIR / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{save_tag}.npz"
    np.savez_compressed(
        out_path,
        bg_est=bg_est.astype(np.float16),
        signed_res=signed_res.astype(np.float16),
        vessel_cont=vessel_cont_from_S.astype(np.float16),
        vessel_cont_bg_minus_ori=vessel_cont_from_bg.astype(np.float16),
        raw_S_255=raw_S_255.astype(np.float16),
        frame_ids=np.arange(start_frame, start_frame + WIN_LEN, dtype=np.int32),
    )
    meta = {
        "save_tag": save_tag,
        "seq": seq,
        "start_frame": start_frame,
        "end_frame_inclusive": start_frame + WIN_LEN - 1,
        "num_frames": WIN_LEN,
        "bn_mode": bn_mode,
        "pad": PAD,
        "patch": PATCH,
        "stride": STRIDE,
        "window_blend": "0.15 + 0.85 * outer(hanning(64), hanning(64))",
        "total_patches": total_patches,
        "threads_per_band": threads_list,
        "runtime_s": round(total_s, 2),
        "ms_per_frame": round(total_s / WIN_LEN * 1000, 1),
    }
    (out_dir / f"{save_tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MERGED] {out_path} ({total_s:.1f}s total, {meta['ms_per_frame']} ms/frame)", flush=True)


def merge_seq_538(bn_mode: str, tag_w0: str = "538-10-1_f00_19", tag_w1: str = "538-10-1_f12_31"):
    """Temporally blend 538-10-1 [0..19] and tail window [12..31] into full 32/32 frames counted once."""
    seq = "538-10-1"
    data = load_sequence(seq)
    T = data["num_frames"]
    assert T == 32
    ori_f = data["ori"].astype(np.float32)

    c0 = np.load(RPCA_V2_DIR / "chunks" / f"{tag_w0}.npz")
    c1 = np.load(RPCA_V2_DIR / "chunks" / f"{tag_w1}.npz")
    m0 = json.loads((RPCA_V2_DIR / "chunks" / f"{tag_w0}_meta.json").read_text())
    m1 = json.loads((RPCA_V2_DIR / "chunks" / f"{tag_w1}_meta.json").read_text())

    # Linear temporal ramp weights over the 8-frame overlap [12..19]
    acc_bg = np.zeros((T, 512, 512), dtype=np.float32)
    acc_s = np.zeros((T, 512, 512), dtype=np.float32)
    acc_w = np.zeros((T, 1, 1), dtype=np.float32)

    f0 = c0["frame_ids"]
    f1 = c1["frame_ids"]
    for idx, fid in enumerate(f0):
        # Taper down smoothly from 1.0 at frame 11 to 0.1 at frame 19
        w = 1.0 if fid <= 11 else max(0.1, 1.0 - 0.9 * (fid - 11) / 8.0)
        acc_bg[fid] += w * c0["bg_est"][idx].astype(np.float32)
        acc_s[fid] += w * c0["raw_S_255"][idx].astype(np.float32)
        acc_w[fid] += w

    for idx, fid in enumerate(f1):
        # Taper up smoothly from 0.1 at frame 12 to 1.0 at frame 20
        w = 1.0 if fid >= 20 else max(0.1, 1.0 - 0.9 * (20 - fid) / 8.0)
        acc_bg[fid] += w * c1["bg_est"][idx].astype(np.float32)
        acc_s[fid] += w * c1["raw_S_255"][idx].astype(np.float32)
        acc_w[fid] += w

    assert float(acc_w.min()) > 0.0
    bg_est = acc_bg / acc_w
    raw_S_255 = acc_s / acc_w
    signed_res = bg_est - ori_f
    vessel_cont = np.clip(raw_S_255, 0.0, 255.0)
    vessel_cont_bg_ori = np.clip(signed_res, 0.0, 255.0)

    out_dir = RPCA_V2_DIR / "full_seq"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "538-10-1.npz"
    np.savez_compressed(
        out_path,
        bg_est=bg_est.astype(np.float16),
        signed_res=signed_res.astype(np.float16),
        vessel_cont=vessel_cont.astype(np.float16),
        vessel_cont_bg_minus_ori=vessel_cont_bg_ori.astype(np.float16),
        raw_S_255=raw_S_255.astype(np.float16),
    )
    meta = {
        "seq": seq,
        "num_frames": T,
        "covered_frames": T,
        "windows": [[0, 19], [12, 31]],
        "overlap_frames": [12, 19],
        "bn_mode": bn_mode,
        "runtime_s": round(float(m0["runtime_s"]) + float(m1["runtime_s"]), 2),
        "ms_per_frame_effective": round((float(m0["runtime_s"]) + float(m1["runtime_s"])) / T * 1000, 1),
    }
    (out_dir / "538-10-1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MERGED 538 FULL 32/32] {out_path} ({meta['runtime_s']}s total)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=str)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--row_start", type=int, default=0)
    parser.add_argument("--row_end", type=int, default=N_GRID)
    parser.add_argument("--bn_mode", type=str, default="author_batch_stats")
    parser.add_argument("--save_tag", type=str)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--merge_only", action="store_true")
    parser.add_argument("--merge_seq_538", action="store_true")
    args = parser.parse_args()

    if args.merge_seq_538:
        merge_seq_538(args.bn_mode)
    elif args.merge_only:
        merge_parts(args.save_tag, args.seq, args.start_frame, args.bn_mode)
    else:
        run_row_band(args.seq, args.start_frame, args.row_start, args.row_end, args.bn_mode, args.save_tag, args.threads)


if __name__ == "__main__":
    main()
