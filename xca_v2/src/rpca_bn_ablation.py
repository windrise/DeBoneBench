#!/usr/bin/env python3
"""Paired BatchNorm & normalization ablation for Binjie-Qin/RPCA-UNet on 16 raw 64x64x20 patches.

Strict isolation guarantees:
  - Weights frozen (requires_grad_(False)), executed strictly under torch.no_grad().
  - No training, no fine-tuning, no permanent mutation of running_mean / running_var / num_batches_tracked.
  - Compares 3 modes on the exact same 16 raw patches (4 per sequence):
      1) eval_running_stats       : net.eval() (historical v1 runner behavior)
      2) author_batch_stats       : net.train() + every BatchNorm2d.track_running_stats = False
                                    (matches author test.py batch statistics without mutating buffers)
      3) author_batch_stats_normD : same as (2) with patch D divided by max(|D|) per DataSet_Unfolded.py
  - Audits parameter count, BatchNorm2d count, exp_L/exp_S thresholds, SHA256 digest before/after,
    S polarity (+S vs -S AP & correlation with bg_gt - ori), and L+S reconstruction residual.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR / "xca_v2/src"))
from xca_io import MATCHED_WINDOWS, SEQUENCES, load_sequence  # noqa: E402

REPO_DIR = BASE_DIR / "repos/RPCA-UNet"
CKPT_PATH = REPO_DIR / "Results/XCA_RPCA-UNet_Model_al0.40_Tr12000_epoch50_lr1.00e-04.pkl"
OUT_JSON = BASE_DIR / "xca_v2/outputs/rpca_bn_ablation.json"
OUT_VIS = BASE_DIR / "xca_v2/outputs/rpca_bn_patches"


def state_dict_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def select_16_patches(seqs):
    """Deterministically pick 4 interior 64x64x20 patches per sequence from its matched window:
    2 vessel-rich, 1 thin-branch / moderate-vessel, 1 background-only (zero or lowest GT).
    Note: patch selection is strictly for diagnostic BN ablation coverage, NOT model tuning.
    """
    candidates = [x for x in range(64, 448 - 63, 32)]  # strictly interior (no border overlap)
    selected = []
    for seq in seqs:
        data = load_sequence(seq, with_reference=True)
        w0, w1 = MATCHED_WINDOWS[seq]
        ori_w = data["ori"][w0:w1].astype(np.float32) / 255.0   # (20, 512, 512)
        gtv_w = data["gt_ves"][w0:w1].astype(np.float32) / 255.0
        gtb_w = data["gt_bg"][w0:w1].astype(np.float32) / 255.0
        gt_bin_w = (data["gt_ves"][w0:w1] > 0)

        scored = []
        for y in candidates:
            for x in candidates:
                frac = float(gt_bin_w[:, y : y + 64, x : x + 64].mean())
                scored.append((frac, y, x))
        scored.sort(key=lambda t: t[0])

        # Background-only (lowest GT frac)
        bg_p = scored[0]
        # 2 vessel-rich (highest non-overlapping if possible)
        v_rich = []
        for item in reversed(scored):
            if all(abs(item[1] - p[1]) >= 64 or abs(item[2] - p[2]) >= 64 for p in v_rich):
                v_rich.append(item)
            if len(v_rich) == 2:
                break
        # 1 moderate/thin-branch patch (closest to 50th percentile of nonzero patches)
        nonzero = [t for t in scored if 0.005 <= t[0] <= 0.08]
        mid_p = nonzero[len(nonzero) // 2] if nonzero else scored[len(scored) // 2]

        picks = [
            ("vessel_rich_1", v_rich[0]),
            ("vessel_rich_2", v_rich[1]),
            ("thin_or_mid", mid_p),
            ("background_only", bg_p),
        ]
        for role, (frac, y, x) in picks:
            d_patch = np.transpose(ori_w[:, y : y + 64, x : x + 64], (1, 2, 0)).copy()   # (64,64,20)
            gv_patch = np.transpose(gtv_w[:, y : y + 64, x : x + 64], (1, 2, 0)).copy()
            gb_patch = np.transpose(gtb_w[:, y : y + 64, x : x + 64], (1, 2, 0)).copy()
            gbin_patch = np.transpose(gt_bin_w[:, y : y + 64, x : x + 64], (1, 2, 0)).copy()
            selected.append({
                "seq": seq,
                "win": [w0, w1 - 1],
                "role": role,
                "y": int(y),
                "x": int(x),
                "gt_frac": round(frac * 100.0, 3),
                "D": d_patch,
                "gt_ves": gv_patch,
                "gt_bg": gb_patch,
                "gt_bin": gbin_patch,
            })
    return selected


def run_single_mode(mode_name: str, ckpt_sd: dict, patches: list, params_net: dict):
    sys.path.insert(0, str(REPO_DIR))
    from classes.Dataset import Converter
    from network.RPCAUNet import RPCAUNet

    net = RPCAUNet(params_net)
    # Deep copy state dict so original checkpoint dict can never be mutated
    sd_copy = {k: v.clone() for k, v in ckpt_sd.items()}
    net.load_state_dict(sd_copy)
    for p in net.parameters():
        p.requires_grad_(False)

    bn_layers = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    if mode_name == "eval_running_stats":
        net.eval()
    elif mode_name in ("author_batch_stats", "author_batch_stats_normD"):
        net.train()
        for bn in bn_layers:
            bn.track_running_stats = False
            bn.running_mean = None
            bn.running_var = None
    else:
        raise ValueError(mode_name)

    conter = Converter()
    formout = {"pres": "concat", "shape": (64, 64, 20)}

    outputs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, item in enumerate(patches):
            d_in = item["D"]
            scale = 1.0
            if mode_name == "author_batch_stats_normD":
                mx = float(np.max(np.abs(d_in)))
                scale = mx if mx > 0 else 1.0
                d_in = d_in / scale
            t_in = torch.from_numpy(d_in.astype(np.float32))
            outL, outS = net(t_in)
            outL_np, outS_np = conter.torch2np([outL, outS], [formout, formout])
            outL_np = outL_np.astype(np.float32) * scale
            outS_np = outS_np.astype(np.float32) * scale
            outputs.append((outL_np, outS_np))
            if (idx + 1) % 4 == 0:
                print(f"  [{mode_name}] {idx+1}/{len(patches)} patches elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    return outputs, elapsed, len(bn_layers), sum(p.numel() for p in net.parameters()), net


def main():
    torch.set_num_threads(4)
    OUT_VIS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    print("[BN-Ablation] Loading checkpoint & computing initial SHA256...", flush=True)
    ckpt_sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    sha_before = state_dict_sha256(ckpt_sd)
    bn_buffer_keys = [k for k in ckpt_sd.keys() if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k]
    params_net = {"layers": 4, "kernel": [(5, 1)] * 2 + [(3, 1)] * 2, "coef_L": 0.4, "coef_S": 1.8, "CalInGPU": False}

    patches = select_16_patches(SEQUENCES)
    print(f"[BN-Ablation] Selected {len(patches)} interior 64x64x20 patches.", flush=True)

    modes = ["eval_running_stats", "author_batch_stats", "author_batch_stats_normD"]
    all_out = {}
    mode_times = {}
    n_bn = 0
    n_params = 0
    exp_l = None
    exp_s = None

    for m in modes:
        print(f"[BN-Ablation] Running mode: {m} ...", flush=True)
        outs, dt, n_bn, n_params, net_ref = run_single_mode(m, ckpt_sd, patches, params_net)
        all_out[m] = outs
        mode_times[m] = round(dt, 2)
        if exp_l is None:
            el, es = net_ref.getexp_LS()
            exp_l = [round(float(v), 5) for v in el]
            exp_s = [round(float(v), 5) for v in es]

    # Verify original checkpoint dict is byte-identical after all runs!
    sha_after = state_dict_sha256(ckpt_sd)
    assert sha_before == sha_after, "ERROR: Checkpoint buffers were mutated!"

    # Aggregate & per-patch diagnostics
    patch_records = []
    agg = {m: {"ap_pos_S": [], "ap_neg_S": [], "corr_posS_diff": [], "corr_S_gtves": [], "bg_mae_255": [], "bg_out_mae_255": [], "recon_mae_255": []} for m in modes}
    diff_eval_vs_batch_S = []
    diff_eval_vs_batch_L = []

    for i, item in enumerate(patches):
        D = item["D"]
        gt_bin = item["gt_bin"]
        gt_bg = item["gt_bg"]
        gt_ves = item["gt_ves"]
        true_diff = gt_bg - D  # positive where dark vessel sits
        has_gt = bool(gt_bin.sum() > 0)
        has_both = has_gt and (gt_bin.sum() < gt_bin.size)

        rec = {
            "idx": i,
            "seq": item["seq"],
            "win": item["win"],
            "role": item["role"],
            "y": item["y"],
            "x": item["x"],
            "gt_frac_pct": item["gt_frac"],
            "modes": {},
        }
        evalL, evalS = all_out["eval_running_stats"][i]
        batchL, batchS = all_out["author_batch_stats"][i]
        dS_eb = float(np.abs(batchS - evalS).mean() * 255.0)
        dL_eb = float(np.abs(batchL - evalL).mean() * 255.0)
        rec["mae_batch_vs_eval_S_255"] = round(dS_eb, 3)
        rec["mae_batch_vs_eval_L_255"] = round(dL_eb, 3)
        diff_eval_vs_batch_S.append(dS_eb)
        diff_eval_vs_batch_L.append(dL_eb)

        for m in modes:
            outL, outS = all_out[m][i]
            y = gt_bin.reshape(-1).astype(np.uint8)
            s_flat = outS.reshape(-1).astype(np.float64)
            ap_pos = float(average_precision_score(y, s_flat)) if has_both else None
            ap_neg = float(average_precision_score(y, -s_flat)) if has_both else None
            corr_diff = float(np.corrcoef(s_flat, true_diff.reshape(-1))[0, 1]) if (np.std(s_flat) > 1e-8 and np.std(true_diff) > 1e-8) else None
            # Check correlation with vessel_k PNG inside GT (note vessel_k is dark-on-black or bright-on-black)
            corr_vgt = float(np.corrcoef(outS[gt_bin], gt_ves[gt_bin])[0, 1]) if (has_gt and gt_bin.sum() > 10 and np.std(outS[gt_bin]) > 1e-8 and np.std(gt_ves[gt_bin]) > 1e-8) else None
            bg_mae = float(np.abs(outL - gt_bg).mean() * 255.0)
            bg_out_mae = float(np.abs(outL[~gt_bin] - D[~gt_bin]).mean() * 255.0) if np.any(~gt_bin) else None
            recon_mae = float(np.abs((outL - outS) - D).mean() * 255.0)  # check D ≈ L - S
            recon_add_mae = float(np.abs((outL + outS) - D).mean() * 255.0)  # check D ≈ L + S

            rec["modes"][m] = {
                "S_min": round(float(outS.min()), 4),
                "S_mean": round(float(outS.mean()), 4),
                "S_max": round(float(outS.max()), 4),
                "S_std": round(float(outS.std()), 4),
                "L_min": round(float(outL.min()), 4),
                "L_mean": round(float(outL.mean()), 4),
                "L_max": round(float(outL.max()), 4),
                "L_std": round(float(outL.std()), 4),
                "ap_pos_S": round(ap_pos, 4) if ap_pos is not None else None,
                "ap_neg_S": round(ap_neg, 4) if ap_neg is not None else None,
                "corr_posS_vs_bg_minus_ori": round(corr_diff, 4) if corr_diff is not None else None,
                "corr_posS_vs_gt_ves_in_mask": round(corr_vgt, 4) if corr_vgt is not None else None,
                "bg_mae_255": round(bg_mae, 3),
                "bg_out_mae_255": round(bg_out_mae, 3) if bg_out_mae is not None else None,
                "recon_L_minus_S_mae_255": round(recon_mae, 3),
                "recon_L_plus_S_mae_255": round(recon_add_mae, 3),
            }
            if ap_pos is not None:
                agg[m]["ap_pos_S"].append(ap_pos)
                agg[m]["ap_neg_S"].append(ap_neg)
            if corr_diff is not None:
                agg[m]["corr_posS_diff"].append(corr_diff)
            if corr_vgt is not None:
                agg[m]["corr_S_gtves"].append(corr_vgt)
            agg[m]["bg_mae_255"].append(bg_mae)
            if bg_out_mae is not None:
                agg[m]["bg_out_mae_255"].append(bg_out_mae)
            agg[m]["recon_mae_255"].append(recon_mae)

        patch_records.append(rec)

        # Save visual middle frame (t=10) strip for the 4 vessel_rich_1 patches (1 per seq)
        if item["role"] == "vessel_rich_1":
            t_mid = 10
            tiles = [
                np.clip(D[:, :, t_mid] * 255.0, 0, 255).astype(np.uint8),
                np.clip(gt_bg[:, :, t_mid] * 255.0, 0, 255).astype(np.uint8),
                np.clip((1.0 - evalS[:, :, t_mid]) * 255.0, 0, 255).astype(np.uint8),
                np.clip((1.0 - batchS[:, :, t_mid]) * 255.0, 0, 255).astype(np.uint8),
                np.clip(evalL[:, :, t_mid] * 255.0, 0, 255).astype(np.uint8),
                np.clip(batchL[:, :, t_mid] * 255.0, 0, 255).astype(np.uint8),
                (gt_bin[:, :, t_mid].astype(np.uint8) * 255),
            ]
            # Upscale 2x nearest for crisp viewing
            strip = np.hstack([cv2.resize(t, (128, 128), interpolation=cv2.INTER_NEAREST) for t in tiles])
            cv2.imwrite(str(OUT_VIS / f"ablation_{item['seq']}_vr1.png"), strip)

    summary = {}
    for m in modes:
        def mean_or_none(lst):
            return round(float(np.mean(lst)), 4) if lst else None
        summary[m] = {
            "elapsed_s_16_patches": mode_times[m],
            "mean_ap_pos_S": mean_or_none(agg[m]["ap_pos_S"]),
            "mean_ap_neg_S": mean_or_none(agg[m]["ap_neg_S"]),
            "mean_corr_posS_vs_bg_minus_ori": mean_or_none(agg[m]["corr_posS_diff"]),
            "mean_corr_posS_vs_gt_ves_in_mask": mean_or_none(agg[m]["corr_S_gtves"]),
            "mean_bg_mae_255": mean_or_none(agg[m]["bg_mae_255"]),
            "mean_bg_out_mae_255": mean_or_none(agg[m]["bg_out_mae_255"]),
            "mean_recon_L_minus_S_mae_255": mean_or_none(agg[m]["recon_mae_255"]),
        }

    # Polarity determination
    ap_pos_eval = summary["eval_running_stats"]["mean_ap_pos_S"] or 0.0
    ap_neg_eval = summary["eval_running_stats"]["mean_ap_neg_S"] or 0.0
    ap_pos_bat = summary["author_batch_stats"]["mean_ap_pos_S"] or 0.0
    ap_neg_bat = summary["author_batch_stats"]["mean_ap_neg_S"] or 0.0

    result = {
        "checkpoint": str(CKPT_PATH),
        "params": n_params,
        "params_m": round(n_params / 1e6, 3),
        "num_batchnorm2d_layers": n_bn,
        "num_bn_buffer_keys_in_ckpt": len(bn_buffer_keys),
        "learned_exp_L": exp_l,
        "learned_exp_S": exp_s,
        "ckpt_sha256_before": sha_before,
        "ckpt_sha256_after": sha_after,
        "permanent_bn_buffers_mutated": (sha_before != sha_after),
        "num_patches": len(patches),
        "mean_mae_batch_vs_eval_S_255": round(float(np.mean(diff_eval_vs_batch_S)), 3),
        "mean_mae_batch_vs_eval_L_255": round(float(np.mean(diff_eval_vs_batch_L)), 3),
        "summary": summary,
        "polarity_verdict": (
            "S>0 is dark-vessel residual (1-S renders dark vessel on bright background, matching repo test.py line 147)"
            if max(ap_pos_eval, ap_pos_bat) >= max(ap_neg_eval, ap_neg_bat)
            else "S<0 correlates with vessel (inverted polarity!)"
        ),
        "recommended_mode": max(modes, key=lambda m: summary[m]["mean_ap_pos_S"] or -1.0),
        "patches": patch_records,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== BN ABLATION SUMMARY ===")
    print(json.dumps({k: v for k, v in result.items() if k != "patches"}, indent=2, ensure_ascii=False))
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
