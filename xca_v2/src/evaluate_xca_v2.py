#!/usr/bin/env python3
"""Strict, leak-free XCA v2 evaluator separating 277-frame full sequences and 80-frame matched windows.

Incorporates:
  - Corrected thin-centerline recall on full-GT skeleton points with EDT local radius <= 2.0 px
    BEFORE intersecting with valid_fov (reports strict and <=2.0 px Euclidean tolerance separately,
    empty denominator -> None / "NA" with explicit valid/NA frame counts and total pixel count).
  - Old gt & (EDT <= 2.0) formula retained explicitly renamed as gt_boundary_band_recall.
  - Darker half of gt_bg metric renamed to dark_bg_proxy_cnr (暗背景代理，非脊柱ROI).
  - Intensity-scale audit per method proving whether output is raw grayscale subtraction
    (bg_est - ori, no rescaling) vs uncalibrated network foreground (RPCA S).
  - Strict GT isolation: GT is never used for blank-frame detection, reference selection,
    registration, fusion, or tuning; LOSO thresholds are calibrated on the other 3 sequences only.

Outputs:
  - benchmark_summary_277.json
  - benchmark_summary_80win.json
  - per_frame_metrics.csv
  - leaderboard_xca_v2.csv
  - selected_visual_frames.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR / "xca_v2/src"))
from metrics_xca import (  # noqa: E402
    calibrate_loso_thresholds,
    compute_continuous_metrics,
    compute_threshold_metrics,
    precompute_gt_geometry,
)
from xca_io import (  # noqa: E402
    FIXED_FRAMES,
    MATCHED_WINDOWS,
    OUT_ROOT,
    SEQUENCES,
    get_eml_frames,
    load_sequence,
)

BASELINES = [
    "temporal_median",
    "multiscale_darkline",
    "vessel_guided_inpaint",
    "reg_subtraction",
    "hybrid_reg_prior_fusion",
]

TAU_FIXED = 12.0

METHOD_SUBTRACTION_AUDIT = {
    "temporal_median": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(bg_est - ori, 0, 255)",
        "intensity_rescaling_note": "无强度重标定；原始 uint8 灰度域像素级时间中值减影，保留真实灰阶。",
    },
    "multiscale_darkline": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(max_r top3_mean_k(min(I_+, I_-) - ori), 0, 255)",
        "intensity_rescaling_note": "无强度重标定；直接为原始灰度双侧暗线差值，用作结构先验基线，非时序背景减影。",
    },
    "vessel_guided_inpaint": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(bg_spatial - ori, 0, 255)",
        "intensity_rescaling_note": "无强度重标定；软血管概率仅作为归一化高斯权重 (1-p_v)^2 补全背景，最终仍直接做灰度减影 bg_est - ori，无硬门控。",
    },
    "reg_subtraction": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(bg_reg - ori, 0, 255)",
        "intensity_rescaling_note": "无强度重标定；仅对参考帧做低频加性曝光对齐 (sigma=25) 后稳健聚合背景并做灰度减影。",
    },
    "hybrid_reg_prior_fusion": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(bg_hybrid - ori, 0, 255) 其中 bg_hybrid = alpha*bg_temp + (1-alpha)*bg_spatial",
        "intensity_rescaling_note": "无强度重标定；融合仅发生在无造影背景估计阶段（按前反向配准置信度、非血管概率、曝光一致性加权），最终输出严格为 clip(bg_est - ori, 0, 255)。",
    },
    "rpca_unet_v1_eval_hist": {
        "is_raw_grayscale_subtraction": False,
        "formula": "255 - output_png (≈ S * 255, net.eval())",
        "intensity_rescaling_note": "非物理灰度减影：历史 v1 直接使用网络前景分量 S（经 255-output 还原），未用 bg_est - ori。",
    },
    "rpca_unet_v2_batch_S": {
        "is_raw_grayscale_subtraction": False,
        "formula": "clip(raw_S * 255, 0, 255) (author_batch_stats)",
        "intensity_rescaling_note": "非严格物理灰度减影：网络输出 S 在血管内呈明显对比度拉伸（高于真实 bg_gt-ori 衰减），近似分割响应，未做后处理重标定。",
    },
    "rpca_unet_v2_batch_bg_minus_ori": {
        "is_raw_grayscale_subtraction": True,
        "formula": "clip(L*255 - ori, 0, 255) (author_batch_stats)",
        "intensity_rescaling_note": "无强度重标定；直接取 RPCA-UNet v2 背景输出 L*255 减原图 ori，作为物理连续灰阶对照。",
    },
}


def load_valid_fov(seq: str) -> np.ndarray:
    m = cv2.imread(str(OUT_ROOT / "masks" / f"{seq}_valid_fov.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Missing valid_fov mask for {seq}")
    return m > 127


def load_baseline_seq(method: str, seq: str):
    d = np.load(OUT_ROOT / "baselines" / method / f"{seq}.npz")
    meta = json.loads((OUT_ROOT / "baselines" / method / f"{seq}_meta.json").read_text())
    return {
        "bg_est": d["bg_est"].astype(np.float32),
        "vessel_cont": d["vessel_cont"].astype(np.float32),
        "signed_res": d["signed_res"].astype(np.float32),
        "meta": meta,
    }


def load_rpca_v1_window(seq: str):
    """Load historical v1 RPCA-UNet outputs (net.eval(), unpadded 64x64 box average)."""
    w0, w1 = MATCHED_WINDOWS[seq]
    base = BASE_DIR / "outputs/rpca_unet" / seq
    bgs, ves, sres = [], [], []
    for fid in range(w0, w1):
        bg_i = cv2.imread(str(base / "background_pred" / f"bg{fid}.png"), cv2.IMREAD_GRAYSCALE)
        vp_i = cv2.imread(str(base / "vessel_pred" / f"output{fid}.png"), cv2.IMREAD_GRAYSCALE)
        assert bg_i is not None and vp_i is not None, f"Missing v1 RPCA {seq} f{fid}"
        bg_f = bg_i.astype(np.float32)
        v_f = 255.0 - vp_i.astype(np.float32)
        bgs.append(bg_f)
        ves.append(v_f)
        sres.append(v_f)
    old_res = json.loads((BASE_DIR / "outputs/rpca_unet/rpca_unet_results.json").read_text())
    rt = float(old_res["sequences"][seq]["infer_s"])
    return {
        "bg_est": np.stack(bgs, axis=0),
        "vessel_cont": np.stack(ves, axis=0),
        "signed_res": np.stack(sres, axis=0),
        "frame_ids": list(range(w0, w1)),
        "meta": {"runtime_s": rt, "ms_per_frame": round(rt / (w1 - w0) * 1000, 1)},
    }


def load_rpca_v2_window(seq: str, use_bg_minus_ori: bool = False):
    w0, w1 = MATCHED_WINDOWS[seq]
    tag = f"{seq}_f{w0:02d}_{w1-1:02d}"
    d = np.load(OUT_ROOT / "rpca_v2/chunks" / f"{tag}.npz")
    meta = json.loads((OUT_ROOT / "rpca_v2/chunks" / f"{tag}_meta.json").read_text())
    key = "vessel_cont_bg_minus_ori" if use_bg_minus_ori else "vessel_cont"
    return {
        "bg_est": d["bg_est"].astype(np.float32),
        "vessel_cont": d[key].astype(np.float32),
        "signed_res": d["signed_res"].astype(np.float32),
        "frame_ids": [int(x) for x in d["frame_ids"]],
        "meta": meta,
    }


def load_rpca_v2_538_full(use_bg_minus_ori: bool = False):
    d = np.load(OUT_ROOT / "rpca_v2/full_seq/538-10-1.npz")
    meta = json.loads((OUT_ROOT / "rpca_v2/full_seq/538-10-1_meta.json").read_text())
    key = "vessel_cont_bg_minus_ori" if use_bg_minus_ori else "vessel_cont"
    return {
        "bg_est": d["bg_est"].astype(np.float32),
        "vessel_cont": d[key].astype(np.float32),
        "signed_res": d["signed_res"].astype(np.float32),
        "frame_ids": list(range(32)),
        "meta": meta,
    }


def safe_mean(vals):
    xs = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return round(float(np.mean(xs)), 4) if xs else None


def summarize_thresh_block(rows, prefix: str, fixed_tau=None):
    """Aggregate threshold-dependent metrics with explicit thin-centerline sample counts."""
    nonempty = [r for r in rows if r["has_gt"] == 1]
    strict_key = f"thin_cl_strict_{prefix}_valid"
    tol_key = f"thin_cl_tol2px_{prefix}_valid"
    band_key = f"gt_boundary_band_rec_{prefix}_valid"

    valid_thin_rows = [r for r in nonempty if r["n_thin_cl_px"] > 0 and r[strict_key] is not None]
    na_thin_count = len(nonempty) - len(valid_thin_rows)
    total_thin_px = int(sum(r["n_thin_cl_px"] for r in nonempty))

    out = {}
    if fixed_tau is not None:
        out["threshold"] = fixed_tau
    out.update({
        "vessel_p": safe_mean([r[f"vp_{prefix}_valid"] for r in nonempty]),
        "vessel_r": safe_mean([r[f"vr_{prefix}_valid"] for r in nonempty]),
        "vessel_f1": safe_mean([r[f"vf1_{prefix}_valid"] for r in nonempty]),
        "macro_f1": safe_mean([r[f"mf1_{prefix}_valid"] for r in nonempty]),
        "cldice": safe_mean([r[f"cldice_{prefix}_valid"] for r in nonempty]),
        "thin_cl_recall_strict": safe_mean([r[strict_key] for r in valid_thin_rows]),
        "thin_cl_recall_tol2px": safe_mean([r[tol_key] for r in valid_thin_rows]),
        "thin_cl_valid_frames": len(valid_thin_rows),
        "thin_cl_na_frames": na_thin_count,
        "thin_cl_total_px": total_thin_px,
        "gt_boundary_band_recall": safe_mean([r[band_key] for r in nonempty]),
        "outer32_pos_pct": safe_mean([r[f"outer32_pos_pct_{prefix}"] for r in rows]),
    })
    return out


def evaluate_method_on_seqs(
    method_name: str,
    suite_name: str,
    seq_data: dict,
    seq_preds: dict,
    seq_fovs: dict,
    gt_geoms: dict,
    frame_slices: dict,
    fixed_tau: float = TAU_FIXED,
    compute_loso: bool = True,
    use_external_loso: dict = None,
):
    """Evaluate one method across provided sequences & frame slices."""
    seqs = sorted(seq_preds.keys())

    # Step 1: Collect valid_fov scores for strictly out-of-sequence LOSO calibration
    loso_taus = {}
    if use_external_loso is not None:
        loso_taus = use_external_loso
    elif compute_loso and len(seqs) >= 2:
        cal_in = {}
        for s in seqs:
            fov = seq_fovs[s]
            ori_d = seq_data[s]
            pred_d = seq_preds[s]
            fids = frame_slices[s]
            items = [
                (pred_d["vessel_cont"][local_i][fov].astype(np.float32),
                 (ori_d["gt_ves"][fid][fov] > 0).astype(np.uint8))
                for local_i, fid in enumerate(fids)
            ]
            cal_in[s] = items
        loso_taus = calibrate_loso_thresholds(cal_in, n_candidates=40)
    else:
        for s in seqs:
            loso_taus[s] = fixed_tau

    full_mask = np.ones((512, 512), dtype=bool)
    per_frame_rows = []
    per_seq_summary = {}
    total_rt = 0.0
    total_frames = 0
    empty_gt_total = 0

    vc_gt_samples = []
    td_gt_samples = []

    for s in seqs:
        ori_d = seq_data[s]
        pred_d = seq_preds[s]
        fov = seq_fovs[s]
        fids = frame_slices[s]
        tau_l = float(loso_taus[s])
        seq_rt = float(pred_d["meta"].get("runtime_s", 0.0))
        if suite_name == "80win" and method_name in BASELINES:
            seq_rt = float(pred_d["meta"].get("ms_per_frame", 0.0)) * len(fids) / 1000.0
        total_rt += seq_rt
        total_frames += len(fids)

        seq_rows = []
        empty_gt_s = 0
        for local_i, fid in enumerate(fids):
            vc = pred_d["vessel_cont"][local_i]
            bg = pred_d["bg_est"][local_i]
            ori = ori_d["ori"][fid]
            gtv = ori_d["gt_ves"][fid]
            gtb = ori_d["gt_bg"][fid]
            geom = gt_geoms[s][fid]

            c_val = compute_continuous_metrics(vc, bg, ori, gtv, gtb, fov)
            c_ful = compute_continuous_metrics(vc, bg, ori, gtv, gtb, full_mask)
            if not c_ful["has_gt"]:
                empty_gt_s += 1

            # Collect intensity scale samples inside GT vessel within valid_fov
            gt_in_fov = geom["gt_full"] & fov
            if np.any(gt_in_fov):
                vc_gt_samples.append(vc[gt_in_fov][::4])
                td_gt_samples.append((gtb[gt_in_fov].astype(np.float32) - ori[gt_in_fov].astype(np.float32))[::4])

            fp_fix_full = vc > fixed_tau
            t_fix_val = compute_threshold_metrics(vc, gtv, fov, fixed_tau, full_pred_bin=fp_fix_full, compute_topo=True, gt_geom=geom)
            t_fix_ful = compute_threshold_metrics(vc, gtv, full_mask, fixed_tau, full_pred_bin=fp_fix_full, compute_topo=False)

            fp_los_full = vc > tau_l
            t_los_val = compute_threshold_metrics(vc, gtv, fov, tau_l, full_pred_bin=fp_los_full, compute_topo=True, gt_geom=geom)
            t_los_ful = compute_threshold_metrics(vc, gtv, full_mask, tau_l, full_pred_bin=fp_los_full, compute_topo=False)

            def r5(x):
                return round(x, 5) if x is not None else None

            row = {
                "suite": suite_name,
                "method": method_name,
                "seq": s,
                "frame_id": int(fid),
                "has_gt": int(c_ful["has_gt"]),
                "gt_px_valid": c_val["gt_px"],
                "n_thin_cl_px": t_los_val["n_thin_cl_px"],
                "n_boundary_band_px": t_los_val["n_boundary_band_px"],
                "tau_loso": round(tau_l, 3),
                "tau_fixed": round(fixed_tau, 3),
                # Valid FOV continuous
                "ap_valid": r5(c_val["ap"]),
                "att_corr_valid": r5(c_val["attenuation_corr"]),
                "bg_out_mae_valid": round(c_val["bg_outside_mae"], 4) if c_val["bg_outside_mae"] is not None else None,
                "bg_in_proxy_mae_valid": round(c_val["bg_inside_proxy_mae"], 4) if c_val["bg_inside_proxy_mae"] is not None else None,
                "dark_bg_proxy_cnr_valid": round(c_val["dark_bg_proxy_cnr"], 4) if c_val["dark_bg_proxy_cnr"] is not None else None,
                "bg_grid_jump_ratio": round(c_val["bg_grid_jump_ratio"], 4),
                # Full-image continuous
                "ap_full": r5(c_ful["ap"]),
                "bg_out_mae_full": round(c_ful["bg_outside_mae"], 4) if c_ful["bg_outside_mae"] is not None else None,
                # Valid FOV LOSO
                "vp_loso_valid": r5(t_los_val["vessel_precision"]),
                "vr_loso_valid": r5(t_los_val["vessel_recall"]),
                "vf1_loso_valid": r5(t_los_val["vessel_f1"]),
                "mf1_loso_valid": r5(t_los_val["macro_f1"]),
                "cldice_loso_valid": r5(t_los_val["cldice"]),
                "thin_cl_strict_loso_valid": r5(t_los_val["thin_cl_recall_strict"]),
                "thin_cl_tol2px_loso_valid": r5(t_los_val["thin_cl_recall_tol2px"]),
                "gt_boundary_band_rec_loso_valid": r5(t_los_val["gt_boundary_band_recall"]),
                "outer32_pos_pct_loso": round(t_los_val["outer32_pos_pct"], 3),
                # Full image LOSO
                "vf1_loso_full": r5(t_los_ful["vessel_f1"]),
                "mf1_loso_full": r5(t_los_ful["macro_f1"]),
                # Valid FOV Fixed
                "vp_fix_valid": r5(t_fix_val["vessel_precision"]),
                "vr_fix_valid": r5(t_fix_val["vessel_recall"]),
                "vf1_fix_valid": r5(t_fix_val["vessel_f1"]),
                "mf1_fix_valid": r5(t_fix_val["macro_f1"]),
                "cldice_fix_valid": r5(t_fix_val["cldice"]),
                "thin_cl_strict_fix_valid": r5(t_fix_val["thin_cl_recall_strict"]),
                "thin_cl_tol2px_fix_valid": r5(t_fix_val["thin_cl_recall_tol2px"]),
                "gt_boundary_band_rec_fix_valid": r5(t_fix_val["gt_boundary_band_recall"]),
                "outer32_pos_pct_fix": round(t_fix_val["outer32_pos_pct"], 3),
                # Full image Fixed
                "vf1_fix_full": r5(t_fix_ful["vessel_f1"]),
            }
            seq_rows.append(row)
            per_frame_rows.append(row)

        empty_gt_total += empty_gt_s
        nonempty = [r for r in seq_rows if r["has_gt"] == 1]
        per_seq_summary[s] = {
            "num_frames": len(seq_rows),
            "nonempty_gt_frames": len(nonempty),
            "empty_gt_frames": empty_gt_s,
            "tau_loso": round(tau_l, 3),
            "runtime_s": round(seq_rt, 3),
            "ms_per_frame": round(seq_rt / max(len(seq_rows), 1) * 1000, 2),
            "valid_fov": {
                "ap": safe_mean([r["ap_valid"] for r in nonempty]),
                "att_corr": safe_mean([r["att_corr_valid"] for r in nonempty]),
                "bg_out_mae": safe_mean([r["bg_out_mae_valid"] for r in nonempty]),
                "bg_in_proxy_mae": safe_mean([r["bg_in_proxy_mae_valid"] for r in nonempty]),
                "dark_bg_proxy_cnr": safe_mean([r["dark_bg_proxy_cnr_valid"] for r in nonempty]),
                "bg_grid_jump_ratio": safe_mean([r["bg_grid_jump_ratio"] for r in seq_rows]),
                "loso": summarize_thresh_block(seq_rows, "loso"),
                "fixed": summarize_thresh_block(seq_rows, "fix", fixed_tau=fixed_tau),
            },
            "full_image": {
                "ap": safe_mean([r["ap_full"] for r in nonempty]),
                "bg_out_mae": safe_mean([r["bg_out_mae_full"] for r in nonempty]),
                "loso_vessel_f1": safe_mean([r["vf1_loso_full"] for r in nonempty]),
                "loso_macro_f1": safe_mean([r["mf1_loso_full"] for r in nonempty]),
                "fixed_vessel_f1": safe_mean([r["vf1_fix_full"] for r in nonempty]),
            },
        }

    # Intensity scale audit
    if vc_gt_samples:
        vc_cat = np.concatenate(vc_gt_samples)
        td_cat = np.concatenate(td_gt_samples)
        scale_audit = {
            "vessel_cont_p50_in_gt": round(float(np.percentile(vc_cat, 50)), 2),
            "vessel_cont_p95_in_gt": round(float(np.percentile(vc_cat, 95)), 2),
            "true_diff_p50_in_gt": round(float(np.percentile(td_cat, 50)), 2),
            "true_diff_p95_in_gt": round(float(np.percentile(td_cat, 95)), 2),
        }
    else:
        scale_audit = {}
    scale_audit.update(METHOD_SUBTRACTION_AUDIT.get(method_name, {}))

    all_nonempty = [r for r in per_frame_rows if r["has_gt"] == 1]
    summary = {
        "method": method_name,
        "suite": suite_name,
        "total_frames": total_frames,
        "nonempty_gt_frames": len(all_nonempty),
        "empty_gt_frames": empty_gt_total,
        "runtime_s": round(total_rt, 3),
        "ms_per_frame": round(total_rt / max(total_frames, 1) * 1000, 2),
        "intensity_scale_audit": scale_audit,
        "valid_fov": {
            "ap": safe_mean([r["ap_valid"] for r in all_nonempty]),
            "att_corr": safe_mean([r["att_corr_valid"] for r in all_nonempty]),
            "bg_out_mae": safe_mean([r["bg_out_mae_valid"] for r in all_nonempty]),
            "bg_in_proxy_mae": safe_mean([r["bg_in_proxy_mae_valid"] for r in all_nonempty]),
            "dark_bg_proxy_cnr": safe_mean([r["dark_bg_proxy_cnr_valid"] for r in all_nonempty]),
            "bg_grid_jump_ratio": safe_mean([r["bg_grid_jump_ratio"] for r in per_frame_rows]),
            "loso": summarize_thresh_block(per_frame_rows, "loso"),
            "fixed": summarize_thresh_block(per_frame_rows, "fix", fixed_tau=fixed_tau),
        },
        "full_image": {
            "ap": safe_mean([r["ap_full"] for r in all_nonempty]),
            "bg_out_mae": safe_mean([r["bg_out_mae_full"] for r in all_nonempty]),
            "loso_vessel_f1": safe_mean([r["vf1_loso_full"] for r in all_nonempty]),
            "loso_macro_f1": safe_mean([r["mf1_loso_full"] for r in all_nonempty]),
            "fixed_vessel_f1": safe_mean([r["vf1_fix_full"] for r in all_nonempty]),
        },
        "per_sequence": per_seq_summary,
    }
    return summary, per_frame_rows


def csv_fmt_row(row: dict) -> dict:
    """Format None values as explicit 'NA' for empty-denominator thin-centerline metrics."""
    out = {}
    for k, v in row.items():
        if v is None:
            out[k] = "NA"
        else:
            out[k] = v
    return out


def run_suite_277():
    seq_data = {s: load_sequence(s, with_reference=True) for s in SEQUENCES}
    seq_fovs = {s: load_valid_fov(s) for s in SEQUENCES}
    print("Precomputing full-GT skeletons & EDT geometry for all 277 frames...", flush=True)
    gt_geoms = {
        s: [precompute_gt_geometry(seq_data[s]["gt_ves"][i], max_radius=2.0) for i in range(seq_data[s]["num_frames"])]
        for s in SEQUENCES
    }
    full_slices = {s: list(range(seq_data[s]["num_frames"])) for s in SEQUENCES}

    print("=== Evaluating Suite A: 277-Frame Full Sequences ===", flush=True)
    suite_277 = {
        "suite": "277_full",
        "total_frames": sum(len(full_slices[s]) for s in SEQUENCES),
        "sequences": {s: seq_data[s]["num_frames"] for s in SEQUENCES},
        "tau_fixed": TAU_FIXED,
        "gt_isolation": True,
        "thin_cl_definition": "skeletonize(gt_full) & (EDT(gt_full) <= 2.0) intersected with valid_fov; strict overlap & <=2.0px Euclidean tolerance reported separately; empty denominator -> NA.",
        "dark_bg_proxy_note": "dark_bg_proxy_cnr uses darker half of gt_bg (gt_bg < median(gt_bg)) as a dense/dark background proxy ONLY — NOT an anatomical spine ROI.",
        "methods": {},
        "single_sequence_rpca_v2_538": None,
        "notes": [
            "All 5 training-free baselines evaluated on all 277 native 512x512 frames.",
            "RPCA-UNet v2 538-10-1 full 32/32 (tail-window [12..31] blended) is listed separately and NOT mixed into 277-frame averages.",
            "GT is used strictly for evaluation; LOSO thresholds are calibrated on the other 3 sequences only.",
            "bg_in_proxy_mae and dark_bg_proxy_cnr are proxy metrics (dataset background_k.png is vessel-inpainted ori, NOT bone-only annotation).",
        ],
    }
    pf_277 = []
    for m in BASELINES:
        preds = {s: load_baseline_seq(m, s) for s in SEQUENCES}
        summ, pf = evaluate_method_on_seqs(m, "277_full", seq_data, preds, seq_fovs, gt_geoms, full_slices)
        suite_277["methods"][m] = summ
        pf_277.extend(pf)
        vf = summ["valid_fov"]
        lo = vf["loso"]
        print(
            f"  [277] {m:24s} AP={vf['ap']:.4f} F1={lo['vessel_f1']:.4f} clD={lo['cldice']:.4f} "
            f"thinS={lo['thin_cl_recall_strict']:.4f} thinT2={lo['thin_cl_recall_tol2px']:.4f} "
            f"band={lo['gt_boundary_band_recall']:.4f} bgOut={vf['bg_out_mae']:.2f} "
            f"o32={lo['outer32_pos_pct']:.1f}% t={summ['runtime_s']:.1f}s",
            flush=True,
        )

    if (OUT_ROOT / "rpca_v2/full_seq/538-10-1.npz").exists():
        p538_s = {"538-10-1": load_rpca_v2_538_full(use_bg_minus_ori=False)}
        p538_bg = {"538-10-1": load_rpca_v2_538_full(use_bg_minus_ori=True)}
        s538_s, pf538_s = evaluate_method_on_seqs(
            "rpca_unet_v2_batch_S", "538_full32_only", seq_data, p538_s, seq_fovs, gt_geoms,
            {"538-10-1": list(range(32))}, compute_loso=False, fixed_tau=TAU_FIXED,
        )
        s538_bg, pf538_bg = evaluate_method_on_seqs(
            "rpca_unet_v2_batch_bg_minus_ori", "538_full32_only", seq_data, p538_bg, seq_fovs, gt_geoms,
            {"538-10-1": list(range(32))}, compute_loso=False, fixed_tau=TAU_FIXED,
        )
        suite_277["single_sequence_rpca_v2_538"] = {
            "rpca_unet_v2_batch_S": s538_s,
            "rpca_unet_v2_batch_bg_minus_ori": s538_bg,
            "note": "Evaluated with fixed threshold tau=12.0 (single sequence, no LOSO). Not mixed into 277-frame averages.",
        }
        pf_277.extend(pf538_s)
        pf_277.extend(pf538_bg)

    (OUT_ROOT / "benchmark_summary_277.json").write_text(json.dumps(suite_277, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_ROOT / "_pf_277.json").write_text(json.dumps(pf_277, ensure_ascii=False), encoding="utf-8")
    print(f"Saved benchmark_summary_277.json and _pf_277.json ({len(pf_277)} rows)", flush=True)


def run_suite_80():
    seq_data = {s: load_sequence(s, with_reference=True) for s in SEQUENCES}
    seq_fovs = {s: load_valid_fov(s) for s in SEQUENCES}
    win_slices = {s: list(range(MATCHED_WINDOWS[s][0], MATCHED_WINDOWS[s][1])) for s in SEQUENCES}
    print("Precomputing full-GT skeletons & EDT geometry for 80 matched-window frames only...", flush=True)
    gt_geoms = {}
    for s in SEQUENCES:
        arr = [None] * seq_data[s]["num_frames"]
        for fid in win_slices[s]:
            arr[fid] = precompute_gt_geometry(seq_data[s]["gt_ves"][fid], max_radius=2.0)
        gt_geoms[s] = arr

    print("=== Evaluating Suite B: 80-Frame Matched Windows ===", flush=True)
    suite_80 = {
        "suite": "80win",
        "total_frames": sum(len(win_slices[s]) for s in SEQUENCES),
        "windows": {s: [MATCHED_WINDOWS[s][0], MATCHED_WINDOWS[s][1] - 1] for s in SEQUENCES},
        "tau_fixed": TAU_FIXED,
        "gt_isolation": True,
        "thin_cl_definition": "skeletonize(gt_full) & (EDT(gt_full) <= 2.0) intersected with valid_fov; strict overlap & <=2.0px Euclidean tolerance reported separately; empty denominator -> NA.",
        "dark_bg_proxy_note": "dark_bg_proxy_cnr uses darker half of gt_bg (gt_bg < median(gt_bg)) as a dense/dark background proxy ONLY — NOT an anatomical spine ROI.",
        "methods": {},
        "rpca_v1_legacy_tau55_audit": {},
    }

    rpca_v1_preds = {s: load_rpca_v1_window(s) for s in SEQUENCES}
    summ_v1_55, _ = evaluate_method_on_seqs(
        "rpca_unet_v1_eval_hist", "80win_legacy55", seq_data, rpca_v1_preds, seq_fovs, gt_geoms, win_slices,
        fixed_tau=55.0, compute_loso=False,
    )
    suite_80["rpca_v1_legacy_tau55_audit"] = summ_v1_55

    win_candidates = [("rpca_unet_v1_eval_hist", rpca_v1_preds)]
    if all((OUT_ROOT / "rpca_v2/chunks" / f"{s}_f{MATCHED_WINDOWS[s][0]:02d}_{MATCHED_WINDOWS[s][1]-1:02d}.npz").exists() for s in SEQUENCES):
        win_candidates.append(("rpca_unet_v2_batch_S", {s: load_rpca_v2_window(s, use_bg_minus_ori=False) for s in SEQUENCES}))
        win_candidates.append(("rpca_unet_v2_batch_bg_minus_ori", {s: load_rpca_v2_window(s, use_bg_minus_ori=True) for s in SEQUENCES}))

    for m in BASELINES:
        sliced = {}
        for s in SEQUENCES:
            p = load_baseline_seq(m, s)
            w0, w1 = MATCHED_WINDOWS[s]
            sliced[s] = {
                "bg_est": p["bg_est"][w0:w1],
                "vessel_cont": p["vessel_cont"][w0:w1],
                "signed_res": p["signed_res"][w0:w1],
                "meta": p["meta"],
            }
        win_candidates.append((m, sliced))

    pf_80 = []
    for m, preds in win_candidates:
        summ, pf = evaluate_method_on_seqs(m, "80win", seq_data, preds, seq_fovs, gt_geoms, win_slices)
        suite_80["methods"][m] = summ
        pf_80.extend(pf)
        vf = summ["valid_fov"]
        lo = vf["loso"]
        print(
            f"  [80w] {m:32s} AP={vf['ap']:.4f} F1={lo['vessel_f1']:.4f} clD={lo['cldice']:.4f} "
            f"thinS={lo['thin_cl_recall_strict']:.4f} thinT2={lo['thin_cl_recall_tol2px']:.4f} "
            f"band={lo['gt_boundary_band_recall']:.4f} bgOut={vf['bg_out_mae']:.2f} "
            f"o32={lo['outer32_pos_pct']:.1f}% grid={vf['bg_grid_jump_ratio']:.2f}x",
            flush=True,
        )

    (OUT_ROOT / "benchmark_summary_80win.json").write_text(json.dumps(suite_80, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_ROOT / "_pf_80.json").write_text(json.dumps(pf_80, ensure_ascii=False), encoding="utf-8")
    print(f"Saved benchmark_summary_80win.json and _pf_80.json ({len(pf_80)} rows)", flush=True)


def run_merge():
    suite_277 = json.loads((OUT_ROOT / "benchmark_summary_277.json").read_text(encoding="utf-8"))
    suite_80 = json.loads((OUT_ROOT / "benchmark_summary_80win.json").read_text(encoding="utf-8"))
    pf_277 = json.loads((OUT_ROOT / "_pf_277.json").read_text(encoding="utf-8"))
    pf_80 = json.loads((OUT_ROOT / "_pf_80.json").read_text(encoding="utf-8"))
    all_pf_rows = pf_277 + pf_80

    pf_path = OUT_ROOT / "per_frame_metrics.csv"
    fieldnames = list(all_pf_rows[0].keys())
    with pf_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([csv_fmt_row(r) for r in all_pf_rows])

    lb_rows = []
    for suite_obj in (suite_277, suite_80):
        for m, summ in suite_obj["methods"].items():
            vf = summ["valid_fov"]
            fi = summ["full_image"]
            lo = vf["loso"]
            fx = vf["fixed"]
            sa = summ["intensity_scale_audit"]
            lb_rows.append({
                "suite": suite_obj["suite"],
                "method": m,
                "frames": summ["total_frames"],
                "empty_gt": summ["empty_gt_frames"],
                "is_raw_grayscale_subtraction": sa.get("is_raw_grayscale_subtraction"),
                "ap_valid": vf["ap"],
                "ap_full": fi["ap"],
                "loso_vp_valid": lo["vessel_p"],
                "loso_vr_valid": lo["vessel_r"],
                "loso_vf1_valid": lo["vessel_f1"],
                "loso_vf1_full": fi["loso_vessel_f1"],
                "loso_mf1_valid": lo["macro_f1"],
                "loso_cldice_valid": lo["cldice"],
                "loso_thin_cl_strict_valid": lo["thin_cl_recall_strict"],
                "loso_thin_cl_tol2px_valid": lo["thin_cl_recall_tol2px"],
                "thin_cl_valid_frames": lo["thin_cl_valid_frames"],
                "thin_cl_na_frames": lo["thin_cl_na_frames"],
                "thin_cl_total_px": lo["thin_cl_total_px"],
                "loso_gt_boundary_band_rec_valid": lo["gt_boundary_band_recall"],
                "fix12_vf1_valid": fx["vessel_f1"],
                "fix12_thin_cl_strict_valid": fx["thin_cl_recall_strict"],
                "fix12_thin_cl_tol2px_valid": fx["thin_cl_recall_tol2px"],
                "att_corr_valid": vf["att_corr"],
                "vc_p50_in_gt": sa.get("vessel_cont_p50_in_gt"),
                "vc_p95_in_gt": sa.get("vessel_cont_p95_in_gt"),
                "true_diff_p50_in_gt": sa.get("true_diff_p50_in_gt"),
                "true_diff_p95_in_gt": sa.get("true_diff_p95_in_gt"),
                "bg_out_mae_valid": vf["bg_out_mae"],
                "bg_in_proxy_mae_valid": vf["bg_in_proxy_mae"],
                "dark_bg_proxy_cnr_valid": vf["dark_bg_proxy_cnr"],
                "outer32_pos_pct_loso": lo["outer32_pos_pct"],
                "bg_grid_jump_ratio": vf["bg_grid_jump_ratio"],
                "runtime_s": summ["runtime_s"],
                "ms_per_frame": summ["ms_per_frame"],
            })
    lb_path = OUT_ROOT / "leaderboard_xca_v2.csv"
    with lb_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lb_rows[0].keys()))
        writer.writeheader()
        writer.writerows([csv_fmt_row(r) for r in lb_rows])

    vis_sel = {}
    for s in SEQUENCES:
        rows_s = [r for r in pf_277 if r["suite"] == "277_full" and r["method"] == "hybrid_reg_prior_fusion" and r["seq"] == s]
        worst_ap = min(rows_s, key=lambda r: r["ap_valid"] if r["ap_valid"] is not None else 9.0)["frame_id"]
        worst_bg = max(rows_s, key=lambda r: r["bg_out_mae_valid"] if r["bg_out_mae_valid"] is not None else -1.0)["frame_id"]
        eml = get_eml_frames(suite_277["sequences"][s])
        vis_sel[s] = {
            "fixed": FIXED_FRAMES[s],
            "eml": eml,
            "worst_ap_hybrid": int(worst_ap),
            "worst_bg_mae_hybrid": int(worst_bg),
            "matched_window": [MATCHED_WINDOWS[s][0], MATCHED_WINDOWS[s][1] - 1],
        }
    (OUT_ROOT / "selected_visual_frames.json").write_text(json.dumps(vis_sel, indent=2), encoding="utf-8")
    print(f"Merged {pf_path.name} ({len(all_pf_rows)} rows), {lb_path.name} ({len(lb_rows)} rows), and selected_visual_frames.json", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["277", "80", "merge", "all"], default="all")
    args = parser.parse_args()
    if args.suite in ("277", "all"):
        run_suite_277()
    if args.suite in ("80", "all"):
        run_suite_80()
    if args.suite in ("merge", "all"):
        run_merge()


if __name__ == "__main__":
    main()
