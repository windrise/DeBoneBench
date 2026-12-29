#!/usr/bin/env python3
"""Strict, corrected XCA evaluation metrics (native 512x512, exact argument order).

Fixes vs historical v1 & initial xca_v2 draft:
  - precision_score / recall_score / f1_score strictly called as (y_true=gt_bin, y_pred=pred_bin).
  - Never resizes GT with bilinear interpolation (uses native 512x512 binary mask).
  - Separates Full-image (512x512) and Valid-FOV metrics.
  - Reports empty-GT frames separately when present (never silently mixes NaN/0 into averages).
  - Thin-branch recall computed on full-GT skeleton points whose EDT local radius <= 2.0 px
    BEFORE intersecting with valid_fov (avoids counting wide trunk rims!). Reports both strict
    overlap and <=2.0 px Euclidean tolerance separately, with empty denominator -> None (NA)
    plus explicit pixel counts; old gt & (EDT(gt) <= 2.0) is retained explicitly renamed as
    gt_boundary_band_recall.
  - Renames dark-half background CNR to dark_bg_proxy_cnr (暗背景代理; NOT an anatomical spine ROI).
  - Adds continuous AP, clDice, attenuation Pearson r, background preservation/proxy MAE,
    outer-32px positive share, and 32px grid jump ratio.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

OUTER32_MASK = np.ones((512, 512), dtype=bool)
OUTER32_MASK[32:480, 32:480] = False

GRID32_BOUNDARY_IDX = [k for k in range(31, 383, 32)]
NONGRID32_IDX = [k for k in range(383) if k not in GRID32_BOUNDARY_IDX]


def compute_grid_jump_ratio(bg_img: np.ndarray):
    """Central 384x384 [64:448, 64:448] mean |grad| at 32px grid lines vs non-grid lines."""
    c = bg_img[64:448, 64:448].astype(np.float32)
    dy = np.abs(np.diff(c, axis=0))
    dx = np.abs(np.diff(c, axis=1))
    g_jump = 0.5 * (float(dy[GRID32_BOUNDARY_IDX, :].mean()) + float(dx[:, GRID32_BOUNDARY_IDX].mean()))
    ng_jump = 0.5 * (float(dy[NONGRID32_IDX, :].mean()) + float(dx[:, NONGRID32_IDX].mean()))
    return g_jump, ng_jump, (g_jump / max(ng_jump, 1e-6))


def precompute_gt_geometry(gt_ves: np.ndarray, max_radius: float = 2.0) -> dict:
    """Compute EDT & skeleton on the FULL GT mask BEFORE intersecting with valid_fov.

    Returns dict with:
      - gt_full            : bool (gt_ves > 0)
      - dist_full          : float64 EDT inside gt_full
      - skel_full          : bool skeletonize(gt_full)
      - thin_cl_full       : bool skel_full & (dist_full <= max_radius)
      - boundary_band_full : bool gt_full & (dist_full <= max_radius) [old rim-contaminated formula]
    """
    gt_full = gt_ves > 0
    if not np.any(gt_full):
        empty = np.zeros_like(gt_full, dtype=bool)
        return {
            "gt_full": empty,
            "dist_full": np.zeros(gt_full.shape, dtype=np.float64),
            "skel_full": empty,
            "thin_cl_full": empty,
            "boundary_band_full": empty,
        }
    dist_full = distance_transform_edt(gt_full)
    skel_full = skeletonize(gt_full)
    thin_cl_full = skel_full & (dist_full <= max_radius)
    boundary_band_full = gt_full & (dist_full <= max_radius)
    return {
        "gt_full": gt_full,
        "dist_full": dist_full,
        "skel_full": skel_full,
        "thin_cl_full": thin_cl_full,
        "boundary_band_full": boundary_band_full,
    }


def compute_thin_centerline_recalls(
    gt_geom: dict,
    pred_bin: np.ndarray,
    region_mask: np.ndarray,
    tol_px: float = 2.0,
) -> dict:
    """Evaluate thin-centerline recall (strict & Euclidean <= tol_px) and explicit boundary-band recall."""
    thin_cl = gt_geom["thin_cl_full"] & region_mask
    n_thin_cl_px = int(thin_cl.sum())
    band = gt_geom["boundary_band_full"] & region_mask
    n_boundary_band_px = int(band.sum())
    pred_in_r = pred_bin & region_mask

    if n_thin_cl_px == 0:
        thin_cl_recall_strict = None
        thin_cl_recall_tol2px = None
    else:
        thin_cl_recall_strict = float((thin_cl & pred_in_r).sum()) / n_thin_cl_px
        if not np.any(pred_in_r):
            thin_cl_recall_tol2px = 0.0
        else:
            pred_tol = distance_transform_edt(~pred_in_r) <= tol_px
            thin_cl_recall_tol2px = float((thin_cl & pred_tol).sum()) / n_thin_cl_px

    gt_boundary_band_recall = (
        float((band & pred_in_r).sum()) / n_boundary_band_px if n_boundary_band_px > 0 else None
    )
    return {
        "n_thin_cl_px": n_thin_cl_px,
        "thin_cl_recall_strict": thin_cl_recall_strict,
        "thin_cl_recall_tol2px": thin_cl_recall_tol2px,
        "n_boundary_band_px": n_boundary_band_px,
        "gt_boundary_band_recall": gt_boundary_band_recall,
    }


def compute_cldice(gt_bin: np.ndarray, pred_bin: np.ndarray, gt_skel_in_region: np.ndarray = None):
    """Topological centerline Dice (clDice) on 2D binary masks."""
    gt_sum = int(gt_bin.sum())
    pr_sum = int(pred_bin.sum())
    if gt_sum == 0 or pr_sum == 0:
        return 0.0, 0.0, 0.0
    s_gt = gt_skel_in_region if gt_skel_in_region is not None else skeletonize(gt_bin)
    s_pr = skeletonize(pred_bin)
    s_gt_sum = int(s_gt.sum())
    s_pr_sum = int(s_pr.sum())
    tprec = float((s_pr & gt_bin).sum()) / max(s_pr_sum, 1)
    tsens = float((s_gt & pred_bin).sum()) / max(s_gt_sum, 1)
    cl = (2.0 * tprec * tsens / (tprec + tsens)) if (tprec + tsens) > 0 else 0.0
    return tprec, tsens, cl


def compute_continuous_metrics(
    vessel_cont: np.ndarray,
    bg_est: np.ndarray,
    ori: np.ndarray,
    gt_ves: np.ndarray,
    gt_bg: np.ndarray,
    region_mask: np.ndarray,
):
    """Threshold-free continuous metrics & background/artifact proxies within region_mask."""
    gt_bin_full = gt_ves > 0
    m = region_mask
    y_true = gt_bin_full[m].astype(np.uint8)
    score = vessel_cont[m].astype(np.float64)
    has_gt = bool(y_true.sum() > 0)

    ap = float(average_precision_score(y_true, score)) if (has_gt and y_true.sum() < y_true.size) else None

    # Continuous intensity fidelity: corr(vessel_cont, bg_gt - ori) inside GT vessel pixels
    gt_in_m = m & gt_bin_full
    bg_in_m = m & (~gt_bin_full)
    att_corr = None
    if int(gt_in_m.sum()) > 10:
        a = vessel_cont[gt_in_m].astype(np.float64)
        b = (gt_bg[gt_in_m].astype(np.float64) - ori[gt_in_m].astype(np.float64))
        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            att_corr = float(np.corrcoef(a, b)[0, 1])

    # Background preservation outside GT (measures double-edge ghosting / over-subtraction)
    bg_outside_mae = float(np.abs(bg_est[bg_in_m].astype(np.float64) - ori[bg_in_m].astype(np.float64)).mean()) if np.any(bg_in_m) else None
    # Background proxy inside GT vessel (inpainted pseudo-GT, NOT true bone-only annotation!)
    bg_inside_proxy_mae = float(np.abs(bg_est[gt_in_m].astype(np.float64) - gt_bg[gt_in_m].astype(np.float64)).mean()) if np.any(gt_in_m) else None

    # Dark background proxy CNR: darker half of gt_bg within region_mask (暗背景代理，非脊柱ROI！)
    dark_bg_proxy_cnr = None
    if np.any(gt_in_m) and np.any(bg_in_m):
        bg_med = float(np.median(gt_bg[m].astype(np.float64)))
        dark_zone = m & (gt_bg < bg_med)
        dv = dark_zone & gt_bin_full
        db = dark_zone & (~gt_bin_full)
        if int(dv.sum()) > 20 and int(db.sum()) > 100:
            mu_v = float(vessel_cont[dv].astype(np.float64).mean())
            mu_b = float(vessel_cont[db].astype(np.float64).mean())
            sd_b = float(vessel_cont[db].astype(np.float64).std())
            dark_bg_proxy_cnr = (mu_v - mu_b) / max(sd_b, 1e-6)

    g_jump, ng_jump, g_ratio = compute_grid_jump_ratio(bg_est)

    return {
        "has_gt": has_gt,
        "gt_px": int(y_true.sum()),
        "ap": ap,
        "attenuation_corr": att_corr,
        "bg_outside_mae": bg_outside_mae,
        "bg_inside_proxy_mae": bg_inside_proxy_mae,
        "dark_bg_proxy_cnr": dark_bg_proxy_cnr,
        "bg_grid_jump": g_jump,
        "bg_nongrid_jump": ng_jump,
        "bg_grid_jump_ratio": g_ratio,
    }


def compute_threshold_metrics(
    vessel_cont: np.ndarray,
    gt_ves: np.ndarray,
    region_mask: np.ndarray,
    threshold: float,
    full_pred_bin: np.ndarray = None,
    compute_topo: bool = True,
    gt_geom: dict = None,
):
    """Binary & topological metrics at a specified threshold (strictly y_true=gt, y_pred=pred)."""
    if gt_geom is None and compute_topo:
        gt_geom = precompute_gt_geometry(gt_ves, max_radius=2.0)

    gt_bin = (gt_ves > 0) & region_mask
    pred_bin = (vessel_cont > threshold) & region_mask

    # Exact binary & macro P/R/F1 via TP/FP/FN/TN counts (matches sklearn zero_division=0 identically)
    yt = gt_bin & region_mask
    yp = pred_bin & region_mask
    n_tot = int(region_mask.sum())
    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    tn = n_tot - tp - fp - fn
    has_gt = bool((tp + fn) > 0)

    vp = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    vr = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    vf = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    bg_p = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    bg_r = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    bg_f = (2.0 * tn / (2.0 * tn + fn + fp)) if (2.0 * tn + fn + fp) > 0 else 0.0
    mp = 0.5 * (vp + bg_p)
    mr = 0.5 * (vr + bg_r)
    mf = 0.5 * (vf + bg_f)

    if full_pred_bin is None:
        full_pred_bin = vessel_cont > threshold
    fp_sum = int(full_pred_bin.sum())
    outer32_pos_pct = (float((full_pred_bin & OUTER32_MASK).sum()) / fp_sum * 100.0) if fp_sum > 0 else 0.0

    res = {
        "threshold": float(threshold),
        "has_gt": has_gt,
        "pred_pos_px": tp + fp,
        "vessel_precision": float(vp),
        "vessel_recall": float(vr),
        "vessel_f1": float(vf),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "outer32_pos_pct": outer32_pos_pct,
    }
    if compute_topo:
        gt_skel_in_r = gt_geom["skel_full"] & region_mask
        tprec, tsens, cld = compute_cldice(gt_bin, pred_bin, gt_skel_in_region=gt_skel_in_r)
        tc = compute_thin_centerline_recalls(gt_geom, pred_bin, region_mask, tol_px=2.0)
        res.update({
            "tprec": tprec,
            "tsens": tsens,
            "cldice": cld,
            "n_thin_cl_px": tc["n_thin_cl_px"],
            "thin_cl_recall_strict": tc["thin_cl_recall_strict"],
            "thin_cl_recall_tol2px": tc["thin_cl_recall_tol2px"],
            "n_boundary_band_px": tc["n_boundary_band_px"],
            "gt_boundary_band_recall": tc["gt_boundary_band_recall"],
        })
    return res


def calibrate_loso_thresholds(seq_scores_and_gt: dict, n_candidates: int = 40):
    """Leave-One-Sequence-Out (LOSO) threshold calibration maximizing frame-mean Vessel F1.

    Args:
        seq_scores_and_gt: dict[seq -> list of (score_1d_float32, gt_1d_uint8)] on valid_fov.
    Returns:
        dict[target_seq -> optimal_threshold_from_other_3_seqs]
    """
    seqs = sorted(seq_scores_and_gt.keys())
    # Build global candidate grid strictly from pooled score quantiles + uniform range (no GT used for grid!)
    all_samples = []
    for s in seqs:
        for sc, _ in seq_scores_and_gt[s]:
            all_samples.append(sc[::64])  # subsample for speed
    pooled = np.concatenate(all_samples)
    hi = float(np.percentile(pooled, 99.8))
    lo = float(np.percentile(pooled, 70.0))
    if hi <= lo + 1e-6:
        hi = float(pooled.max())
        lo = float(pooled.min())
    cands = np.unique(np.linspace(lo, hi, n_candidates, dtype=np.float64))
    if len(cands) < 2:
        return {s: float(cands[0]) if len(cands) else 10.0 for s in seqs}

    # Precompute per-sequence (TP, FP, FN) vector across all candidates
    per_seq_f1_sums = {}
    per_seq_counts = {}
    for s in seqs:
        f1_sum = np.zeros(len(cands), dtype=np.float64)
        cnt = 0
        for sc, gt in seq_scores_and_gt[s]:
            gt_b = gt > 0
            gt_tot = int(gt_b.sum())
            if gt_tot == 0:
                continue
            cnt += 1
            # Vectorized histogram trick for exact fast threshold scan
            pos_sc = sc[gt_b]
            neg_sc = sc[~gt_b]
            # Count > tau via searchsorted on sorted arrays
            pos_sorted = np.sort(pos_sc)
            neg_sorted = np.sort(neg_sc)
            tp = len(pos_sorted) - np.searchsorted(pos_sorted, cands, side="right")
            fp = len(neg_sorted) - np.searchsorted(neg_sorted, cands, side="right")
            fn = gt_tot - tp
            denom = 2.0 * tp + fp + fn
            f1_sum += np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
        per_seq_f1_sums[s] = f1_sum
        per_seq_counts[s] = cnt

    tau_loso = {}
    for target in seqs:
        sum_other = np.zeros(len(cands), dtype=np.float64)
        cnt_other = 0
        for s in seqs:
            if s == target:
                continue
            sum_other += per_seq_f1_sums[s]
            cnt_other += per_seq_counts[s]
        mean_other = sum_other / max(cnt_other, 1)
        best_idx = int(np.argmax(mean_other))
        tau_loso[target] = float(cands[best_idx])
    return tau_loso
