#!/usr/bin/env python3
"""Standalone benchmark runner for RPCA-UNet (Binjie-Qin/RPCA-UNet) on dynamic XCA sequences."""
import argparse
import itertools
import json
import re
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib.image as mpimg
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

BASE = Path(__file__).resolve().parent.parent
REPO_DIR = BASE / "repos/RPCA-UNet"
sys.path.insert(0, str(REPO_DIR))
from classes.Dataset import Converter  # noqa: E402
from network.RPCAUNet import RPCAUNet  # noqa: E402


def tryint(s):
    try:
        return int(s)
    except ValueError:
        return s


def sort_humanly(v_list):
    return sorted(v_list, key=lambda s: [tryint(c) for c in re.split(r"([0-9]+)", s)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=Path,
        default=BASE / "datasets/RPCA_XCA_test",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=BASE / "outputs/rpca_unet",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_DIR / "Results/XCA_RPCA-UNet_Model_al0.40_Tr12000_epoch50_lr1.00e-04.pkl",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seq", default=None, help="Run only this sequence name")
    parser.add_argument("--start_frame", type=int, default=0, help="0-based start frame index for sliding window")
    parser.add_argument("--max_chunks", type=int, default=0, help="Max number of 20-frame chunks to process (0 = all)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cal_in_gpu = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if cal_in_gpu else "cpu")
    args.output_root.mkdir(parents=True, exist_ok=True)

    params_net = {
        "layers": 4,
        "kernel": [(5, 1)] * 2 + [(3, 1)] * 2,
        "coef_L": 0.4,
        "coef_S": 1.8,
        "CalInGPU": cal_in_gpu,
    }
    net = RPCAUNet(params_net)
    state_dict = torch.load(args.ckpt, map_location=device, weights_only=False)
    net.load_state_dict(state_dict)
    net.to(device).eval()

    conter = Converter()
    formout = {"pres": "concat", "shape": (64, 64, 20)}

    seq_dirs = sorted([d for d in args.data_root.iterdir() if d.is_dir()])
    if args.seq:
        seq_dirs = [d for d in seq_dirs if d.name == args.seq]
        assert seq_dirs, f"Sequence {args.seq} not found under {args.data_root}"
    print(f"[RPCA-UNet] Running {len(seq_dirs)} sequences: {[d.name for d in seq_dirs]} device={device}", flush=True)

    out_json = args.output_root / "rpca_unet_results.json"
    if out_json.exists():
        all_results = json.loads(out_json.read_text())
        all_results.setdefault("sequences", {})
    else:
        all_results = {
            "model": "RPCA-UNet",
            "ckpt": str(args.ckpt),
            "device": str(device),
            "threads": args.threads,
            "sequences": {},
        }

    with torch.no_grad():
        for seq_dir in seq_dirs:
            seq_name = seq_dir.name
            out_dir = args.output_root / seq_name
            out_vessel_dir = out_dir / "vessel_pred"
            out_bg_dir = out_dir / "background_pred"
            out_vessel_dir.mkdir(parents=True, exist_ok=True)
            out_bg_dir.mkdir(parents=True, exist_ok=True)

            ori = sort_humanly([f.name for f in seq_dir.iterdir() if ("ori" in f.name or "IMG" in f.name)])
            frames = len(ori)
            output_L = np.zeros((512, 512, frames), dtype=np.float64)
            output_S = np.zeros((512, 512, frames), dtype=np.float64)

            frame_list = deque(maxlen=20)
            chunks_processed = 0
            start_frame = max(0, args.start_frame)
            assert start_frame + 20 <= frames, f"start_frame={start_frame} leaves <20 frames in {seq_name} (total={frames})"
            is_partial = (args.max_chunks > 0) or (start_frame > 0)

            t0 = time.perf_counter()
            for fname in ori[start_frame:]:
                img_d = mpimg.imread(str(seq_dir / fname))
                if img_d.ndim == 3:
                    img_d = img_d[:, :, 0]
                img_d = cv2.resize(img_d, (512, 512))
                frame_list.append(img_d[:, :, None])
                if len(frame_list) == 20:
                    abs_start = start_frame + chunks_processed * 20
                    video_data = np.concatenate(tuple(frame_list), axis=2).astype(np.float32)
                    starts = list(itertools.product(range(0, 512 - 63, 32), range(0, 512 - 63, 32)))
                    for h, w in starts:
                        patch = torch.from_numpy(video_data[h : h + 64, w : w + 64, :]).to(device)
                        outL, outS = net(patch)
                        outL_np, outS_np = conter.torch2np([outL, outS], [formout, formout])
                        output_L[h : h + 64, w : w + 64, abs_start : abs_start + 20] += outL_np
                        output_S[h : h + 64, w : w + 64, abs_start : abs_start + 20] += outS_np
                    chunks_processed += 1
                    end_f = abs_start + 20
                    print(
                        f"    [{seq_name}] chunk {chunks_processed} (frames {abs_start}..{end_f-1}/{frames}) "
                        f"elapsed={time.perf_counter()-t0:.2f}s",
                        flush=True,
                    )
                    frame_list.clear()
                    if args.max_chunks > 0 and chunks_processed >= args.max_chunks:
                        break
                    if end_f > frames - 20:
                        break

            processed_frames = chunks_processed * 20
            win_end = start_frame + processed_frames  # exclusive

            for arr in (output_L, output_S):
                arr[0:32, 32:480, start_frame:win_end] /= 2.0
                arr[32:480, 0:32, start_frame:win_end] /= 2.0
                arr[480:512, 32:480, start_frame:win_end] /= 2.0
                arr[32:480, 480:512, start_frame:win_end] /= 2.0
                arr[32:480, 32:480, start_frame:win_end] /= 4.0

            infer_s = time.perf_counter() - t0

            seq_macro_p, seq_macro_r, seq_macro_f1 = [], [], []
            seq_bin_p, seq_bin_r, seq_bin_f1 = [], [], []
            seq_proc_macro_p, seq_proc_macro_r, seq_proc_macro_f1 = [], [], []
            seq_proc_bin_p, seq_proc_bin_r, seq_proc_bin_f1 = [], [], []
            seq_proc_indices = []

            eval_indices = range(start_frame, win_end) if is_partial else range(frames)
            for i in eval_indices:
                vessel_img = np.clip(1.0 - output_S[:, :, i], 0.0, 1.0)
                vessel_u8 = (vessel_img * 255.0).round().astype(np.uint8)
                bg_img = np.clip(output_L[:, :, i], 0.0, 1.0)
                bg_u8 = (bg_img * 255.0).round().astype(np.uint8)

                cv2.imwrite(str(out_vessel_dir / f"output{i}.png"), vessel_u8)
                cv2.imwrite(str(out_bg_dir / f"bg{i}.png"), bg_u8)

                gt_path = seq_dir / f"vessel_{i + 1}.png"
                if gt_path.exists():
                    gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                    gt_512 = cv2.resize(gt_raw, (512, 512))
                    pred_bin = np.where(vessel_u8 >= 200, 0, 1).reshape(-1)
                    gt_bin = np.where(gt_512 <= 0, 0, 1).reshape(-1)

                    mp = float(precision_score(pred_bin, gt_bin, average="macro", zero_division=0))
                    mr = float(recall_score(pred_bin, gt_bin, average="macro", zero_division=0))
                    mf = float(f1_score(pred_bin, gt_bin, average="macro", zero_division=0))
                    bp = float(precision_score(gt_bin, pred_bin, zero_division=0))
                    br = float(recall_score(gt_bin, pred_bin, zero_division=0))
                    bf = float(f1_score(gt_bin, pred_bin, zero_division=0))

                    seq_macro_p.append(mp)
                    seq_macro_r.append(mr)
                    seq_macro_f1.append(mf)
                    seq_bin_p.append(bp)
                    seq_bin_r.append(br)
                    seq_bin_f1.append(bf)
                    if start_frame <= i < win_end:
                        seq_proc_indices.append(i)
                        seq_proc_macro_p.append(mp)
                        seq_proc_macro_r.append(mr)
                        seq_proc_macro_f1.append(mf)
                        seq_proc_bin_p.append(bp)
                        seq_proc_bin_r.append(br)
                        seq_proc_bin_f1.append(bf)

            best_pos = int(np.argmax(seq_proc_bin_f1)) if seq_proc_bin_f1 else 0
            best_idx = seq_proc_indices[best_pos] if seq_proc_indices else start_frame
            all_results["sequences"][seq_name] = {
                "total_frames": frames,
                "processed_frames": processed_frames,
                "chunks_20": chunks_processed,
                "eval_frame_range": [start_frame, win_end - 1],
                "is_partial_window": is_partial,
                "infer_s": infer_s,
                "s_per_processed_frame": infer_s / max(processed_frames, 1),
                "all_frames_macro_precision": float(np.mean(seq_macro_p)),
                "all_frames_macro_recall": float(np.mean(seq_macro_r)),
                "all_frames_macro_f1": float(np.mean(seq_macro_f1)),
                "proc_only_macro_precision": float(np.mean(seq_proc_macro_p)),
                "proc_only_macro_recall": float(np.mean(seq_proc_macro_r)),
                "proc_only_macro_f1": float(np.mean(seq_proc_macro_f1)),
                "proc_only_vessel_precision": float(np.mean(seq_proc_bin_p)),
                "proc_only_vessel_recall": float(np.mean(seq_proc_bin_r)),
                "proc_only_vessel_f1": float(np.mean(seq_proc_bin_f1)),
                "all_frames_vessel_precision": float(np.mean(seq_bin_p)),
                "all_frames_vessel_recall": float(np.mean(seq_bin_r)),
                "all_frames_vessel_f1": float(np.mean(seq_bin_f1)),
                "best_proc_frame_idx": best_idx,
                "best_proc_frame_vessel_f1": float(seq_proc_bin_f1[best_pos]) if seq_proc_bin_f1 else 0.0,
                "best_proc_frame_macro_f1": float(seq_proc_macro_f1[best_pos]) if seq_proc_macro_f1 else 0.0,
            }
            print(
                f"  [{seq_name}] frames={frames} (proc={processed_frames}, range=[{start_frame},{win_end-1}]) "
                f"time={infer_s:.2f}s ({infer_s/max(processed_frames,1):.3f}s/frame) "
                f"proc_macro_F1={np.mean(seq_proc_macro_f1):.4f} "
                f"proc_vessel_F1={np.mean(seq_proc_bin_f1):.4f} "
                f"best_frame={best_idx} (vesselF1={seq_proc_bin_f1[best_pos]:.4f})",
                flush=True,
            )

    # Recompute weighted summary across all saved sequences
    seqs = all_results["sequences"]
    tot_f = sum(s["total_frames"] for s in seqs.values())
    tot_p = sum(s["processed_frames"] for s in seqs.values())
    tot_t = sum(s["infer_s"] for s in seqs.values())
    any_partial = any(s.get("is_partial_window", False) for s in seqs.values())
    all_weight = (lambda s: s["processed_frames"]) if any_partial else (lambda s: s["total_frames"])
    tot_w = sum(all_weight(s) for s in seqs.values())
    all_results["summary"] = {
        "num_sequences": len(seqs),
        "total_frames": tot_f,
        "total_processed_frames": tot_p,
        "any_partial_window": any_partial,
        "total_infer_s": tot_t,
        "mean_s_per_processed_frame": tot_t / max(tot_p, 1),
        "all_frames_macro_precision": sum(s["all_frames_macro_precision"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
        "all_frames_macro_recall": sum(s["all_frames_macro_recall"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
        "all_frames_macro_f1": sum(s["all_frames_macro_f1"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
        "proc_only_macro_precision": sum(s["proc_only_macro_precision"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "proc_only_macro_recall": sum(s["proc_only_macro_recall"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "proc_only_macro_f1": sum(s["proc_only_macro_f1"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "proc_only_vessel_precision": sum(s["proc_only_vessel_precision"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "proc_only_vessel_recall": sum(s["proc_only_vessel_recall"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "proc_only_vessel_f1": sum(s["proc_only_vessel_f1"] * s["processed_frames"] for s in seqs.values()) / max(tot_p, 1),
        "all_frames_vessel_precision": sum(s["all_frames_vessel_precision"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
        "all_frames_vessel_recall": sum(s["all_frames_vessel_recall"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
        "all_frames_vessel_f1": sum(s["all_frames_vessel_f1"] * all_weight(s) for s in seqs.values()) / max(tot_w, 1),
    }
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"[RPCA-UNet] Saved {out_json}", flush=True)
    print(json.dumps(all_results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
