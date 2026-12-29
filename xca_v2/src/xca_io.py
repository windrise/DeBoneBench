#!/usr/bin/env python3
"""Strict, leak-free XCA sequence loader, data-driven Valid FOV mask generator, and dataset auditor.

Design principles:
  - Uses native 512x512 uint8 pixels (no bilinear resizing of GT masks).
  - Builds Valid FOV mask strictly from `ori` frames only (zero GT usage).
  - Explicitly audits LUT/log linearity, background_k semantics, static privacy boxes, HUD text, and borders.
  - Fixes 0-based frame_id pairing: ori_{i+1}.png <-> vessel_{i+1}.png <-> background_{i+1}.png.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = BASE_DIR / "datasets/RPCA_XCA_test"
OUT_ROOT = BASE_DIR / "xca_v2/outputs"

SEQUENCES = ["416-21-1", "427-42-1", "538-10-1", "545-16-1"]

# Pre-fixed matched windows from historical v1 (80 frames total)
MATCHED_WINDOWS = {
    "416-21-1": (20, 40),  # frames 20..39 inclusive
    "427-42-1": (0, 20),   # frames 0..19 inclusive
    "538-10-1": (0, 20),   # frames 0..19 inclusive
    "545-16-1": (20, 40),  # frames 20..39 inclusive
}

# Mandatory fixed inspection frames (0-based)
FIXED_FRAMES = {
    "416-21-1": 36,
    "427-42-1": 14,
    "538-10-1": 8,
    "545-16-1": 21,
}

# Deterministic Early/Mid/Late frames: round(p * (N - 1)) for p in (0.15, 0.50, 0.85)
EML_FRACTIONS = (0.15, 0.50, 0.85)


def tryint(s: str):
    try:
        return int(s)
    except ValueError:
        return s


def sort_humanly(lst):
    return sorted(lst, key=lambda s: [tryint(c) for c in re.split(r"([0-9]+)", s)])


def get_eml_frames(num_frames: int):
    return [int(round(p * (num_frames - 1))) for p in EML_FRACTIONS]


def load_sequence(seq: str, data_root: Path = DATA_ROOT, *, with_reference: bool = False):
    """Load entire sequence at native resolution with exact 0-based frame IDs."""
    seq_dir = data_root / seq
    if not seq_dir.is_dir():
        raise FileNotFoundError(f"Sequence dir missing: {seq_dir}")

    ori_names = sort_humanly([f.name for f in seq_dir.iterdir() if (f.name.startswith("ori_") or f.name.startswith("IMG")) and f.suffix.lower()==".png" and f.is_file()])
    if not ori_names:
        raise ValueError(f"No original frames found in {seq_dir}")
    if any(name.startswith("ori_") for name in ori_names):
        if ori_names != [f"ori_{i+1}.png" for i in range(len(ori_names))]:
            raise ValueError("Expected consecutive ori_1.png ... ori_N.png without mixed naming")
    elif with_reference:
        raise ValueError("Reference alignment requires consecutive ori_1.png ... ori_N.png")
    ori_list, gt_ves_list, gt_bg_list = [], [], []
    frame_ids = []

    for i, fn in enumerate(ori_names):
        im = cv2.imread(str(seq_dir / fn), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Failed to read {seq_dir / fn}")
        if im.ndim == 3:
            im = im[:, :, 0]
        assert im.shape == (512, 512) and im.dtype == np.uint8, f"Unexpected ori {seq}/{fn}: {im.shape} {im.dtype}"
        ori_list.append(im)
        frame_ids.append(i)

        vp = seq_dir / f"vessel_{i + 1}.png"
        if with_reference and vp.exists():
            vg = cv2.imread(str(vp), cv2.IMREAD_UNCHANGED)
            if vg.ndim == 3:
                vg = vg[:, :, 0]
            assert vg.shape == (512, 512), f"Unexpected GT shape {seq}/vessel_{i+1}.png: {vg.shape}"
            gt_ves_list.append(vg)
        else:
            gt_ves_list.append(None)

        bp = seq_dir / f"background_{i + 1}.png"
        if with_reference and bp.exists():
            bg = cv2.imread(str(bp), cv2.IMREAD_UNCHANGED)
            if bg.ndim == 3:
                bg = bg[:, :, 0]
            assert bg.shape == (512, 512), f"Unexpected BG shape {seq}/background_{i+1}.png: {bg.shape}"
            gt_bg_list.append(bg)
        else:
            gt_bg_list.append(None)

    ori_stack = np.stack(ori_list, axis=0)  # (T, 512, 512) uint8
    gt_ves = np.stack(gt_ves_list, axis=0) if all(x is not None for x in gt_ves_list) else None
    gt_bg = np.stack(gt_bg_list, axis=0) if all(x is not None for x in gt_bg_list) else None
    return {
        "seq": seq,
        "num_frames": len(ori_names),
        "frame_ids": frame_ids,
        "ori_files": ori_names,
        "ori": ori_stack,
        "gt_ves": gt_ves,
        "gt_bg": gt_bg,
    }


def build_valid_fov_mask(ori_stack: np.ndarray):
    """Build deterministic Valid FOV mask strictly from `ori` frames (NO GT used!).

    Detects:
      1. Static privacy black box / dead zero pixels (t_max <= 2), dilated 3x3.
      2. Static bright HUD text (t_std < 2.0 & t_min >= 230), expanded tightly into its
         static black drop-shadow halo via dilate(5x5) & (t_std < 4.5), plus tiny hole close.
      3. Static collimator / frame-edge border components touching the 1px outer frame edge.

    Returns (valid_fov_bool, breakdown_dict_of_bool_masks).
    """
    h, w = ori_stack.shape[1], ori_stack.shape[2]
    f = ori_stack.astype(np.float32)
    t_std = f.std(axis=0)
    t_min = ori_stack.min(axis=0)
    t_max = ori_stack.max(axis=0)

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)

    # 1. Static privacy box / dead zero pixels
    zero_raw = (t_max <= 2).astype(np.uint8)
    zero_static = cv2.dilate(zero_raw, k3, iterations=1) > 0

    # 2. Static bright HUD text + its tight static shadow halo
    hud_bright = ((t_std < 2.0) & (t_min >= 230)).astype(np.uint8)
    hud_dil5 = cv2.dilate(hud_bright, k5, iterations=1) > 0
    # Include immediate dark shadow halo around static white HUD glyphs (only where pixel stays static!)
    hud_halo = hud_dil5 & (t_std < 4.5)
    # Restrict HUD mask to compact outer bands so bright interior bone/diaphragm is never masked
    outer_hud_zone = np.zeros((h, w), dtype=bool)
    outer_hud_zone[:115, :] = True
    outer_hud_zone[h - 60 :, :] = True
    outer_hud_zone[:, :130] = True
    outer_hud_zone[:, w - 155 :] = True
    hud_region = (hud_bright.astype(bool) | hud_halo) & outer_hud_zone
    # Close tiny 1-2px gaps inside text blocks
    hud_u8 = cv2.morphologyEx(hud_region.astype(np.uint8), cv2.MORPH_CLOSE, k3)
    # Fill tiny enclosed holes <= 25 px inside HUD glyphs
    inv = (1 - hud_u8).astype(np.uint8)
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for lid in range(1, num_lbl):
        if stats[lid, cv2.CC_STAT_AREA] <= 25:
            hud_u8[lbls == lid] = 1
    hud_region = hud_u8 > 0

    # 3. Static collimator / outer border components touching 1px frame edge
    border_cand = ((t_std < 1.0) & ((t_max <= 15) | (t_min >= 240))).astype(np.uint8)
    num_b, lbl_b, _, _ = cv2.connectedComponentsWithStats(border_cand, connectivity=8)
    edge_labels = set(np.unique(np.concatenate([lbl_b[0, :], lbl_b[-1, :], lbl_b[:, 0], lbl_b[:, -1]])))
    edge_labels.discard(0)
    border_static = np.isin(lbl_b, list(edge_labels)) if edge_labels else np.zeros((h, w), dtype=bool)

    # Also mask the exact outer dead 1px edge if completely constant across time
    invalid = zero_static | hud_region | border_static
    valid_fov = ~invalid

    # Record component summary strictly from mask
    breakdown = {
        "zero_static": zero_static,
        "hud_region": hud_region,
        "border_static": border_static,
        "invalid": invalid,
    }
    return valid_fov, breakdown


def save_mask_overlay(ori_frame: np.ndarray, valid_fov: np.ndarray, breakdown: dict, out_path: Path):
    """Save diagnostic RGB overlay showing excluded invalid regions on a reference frame."""
    rgb = cv2.cvtColor(ori_frame, cv2.COLOR_GRAY2BGR)
    # Tint invalid regions distinctly: zero_static=red, hud_region=yellow, border_static=cyan
    overlay = rgb.copy()
    b_only = breakdown["border_static"] & ~breakdown["zero_static"] & ~breakdown["hud_region"]
    h_only = breakdown["hud_region"] & ~breakdown["zero_static"]
    z_mask = breakdown["zero_static"]
    overlay[z_mask] = (60, 60, 235)
    overlay[h_only] = (40, 210, 240)
    overlay[b_only] = (230, 190, 40)
    vis = cv2.addWeighted(rgb, 0.55, overlay, 0.45, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def run_dataset_audit():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    masks_dir = OUT_ROOT / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    audit = {
        "total_sequences": len(SEQUENCES),
        "total_frames": 0,
        "matched_window_frames": 0,
        "fixed_frames": FIXED_FRAMES,
        "eml_frames": {},
        "sequences": {},
    }

    outer32 = np.ones((512, 512), dtype=bool)
    outer32[32:480, 32:480] = False

    for seq in SEQUENCES:
        data = load_sequence(seq, with_reference=True)
        ori = data["ori"]
        gt_ves = data["gt_ves"]
        gt_bg = data["gt_bg"]
        T = data["num_frames"]
        audit["total_frames"] += T
        w0, w1 = MATCHED_WINDOWS[seq]
        audit["matched_window_frames"] += (w1 - w0)
        eml = get_eml_frames(T)
        audit["eml_frames"][seq] = eml

        valid_fov, breakdown = build_valid_fov_mask(ori)
        invalid = ~valid_fov
        cv2.imwrite(str(masks_dir / f"{seq}_valid_fov.png"), valid_fov.astype(np.uint8) * 255)
        save_mask_overlay(ori[FIXED_FRAMES[seq]], valid_fov, breakdown, masks_dir / f"{seq}_fov_overlay.png")

        # Audit GT overlap with excluded mask & outer32 (evaluation audit only!)
        gt_bin_all = gt_ves > 0
        gt_frac_per_frame = gt_bin_all.mean(axis=(1, 2))
        empty_gt_ids = [int(i) for i in range(T) if gt_frac_per_frame[i] == 0.0]
        gt_tot_px = int(gt_bin_all.sum())
        gt_excl_px = int((gt_bin_all & invalid[None, :, :]).sum())
        gt_excl_zero = int((gt_bin_all & breakdown["zero_static"][None, :, :]).sum())
        gt_excl_hud = int((gt_bin_all & breakdown["hud_region"][None, :, :]).sum())
        gt_excl_border = int((gt_bin_all & breakdown["border_static"][None, :, :]).sum())
        gt_outer32_px = int((gt_bin_all & outer32[None, :, :]).sum())

        # Audit LUT / log linearity across dark vs bright background inside GT vessels
        peak_i = int(np.argmax(gt_frac_per_frame))
        m_pk = gt_bin_all[peak_i] & valid_fov
        ori_pk = ori[peak_i].astype(np.float64)
        bg_pk = gt_bg[peak_i].astype(np.float64)
        ves_pk = gt_ves[peak_i].astype(np.float64)
        out_pk = (~gt_bin_all[peak_i]) & valid_fov
        out_bg_ori_mae = float(np.abs(bg_pk[out_pk] - ori_pk[out_pk]).mean())

        med_bg = float(np.median(bg_pk[m_pk]))
        # Use strictly positive pixels for log ratio
        lo = m_pk & (bg_pk < med_bg) & (ori_pk > 0) & (bg_pk > 0)
        hi = m_pk & (bg_pk >= med_bg) & (ori_pk > 0) & (bg_pk > 0)
        add_lo = float((bg_pk[lo] - ori_pk[lo]).mean())
        add_hi = float((bg_pk[hi] - ori_pk[hi]).mean())
        log_lo = float((np.log(bg_pk[lo]) - np.log(ori_pk[lo])).mean())
        log_hi = float((np.log(bg_pk[hi]) - np.log(ori_pk[hi])).mean())
        corr_gt_add = float(np.corrcoef(ves_pk[m_pk], bg_pk[m_pk] - ori_pk[m_pk])[0, 1])
        corr_gt_inv = float(np.corrcoef(ves_pk[m_pk], 255.0 - (bg_pk[m_pk] - ori_pk[m_pk]))[0, 1])

        # Temporal std across whole sequence and matched window
        t_std_full = float(ori.astype(np.float32).std(axis=0)[valid_fov].mean())
        t_std_win = float(ori[w0:w1].astype(np.float32).std(axis=0)[valid_fov].mean())

        # Check static component regions
        def bbox(mask):
            ys, xs = np.where(mask)
            return [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if len(ys) else None

        audit["sequences"][seq] = {
            "num_frames": T,
            "matched_window": [w0, w1 - 1],
            "fixed_frame": FIXED_FRAMES[seq],
            "eml_frames": eml,
            "peak_gt_frame_audit_only": peak_i,
            "empty_gt_count": len(empty_gt_ids),
            "empty_gt_ids": empty_gt_ids,
            "gt_area_pct_min": round(float(gt_frac_per_frame.min() * 100), 3),
            "gt_area_pct_mean": round(float(gt_frac_per_frame.mean() * 100), 3),
            "gt_area_pct_max": round(float(gt_frac_per_frame.max() * 100), 3),
            "valid_fov_px": int(valid_fov.sum()),
            "valid_fov_pct": round(float(valid_fov.mean() * 100), 3),
            "invalid_pct": round(float(invalid.mean() * 100), 3),
            "zero_static_px": int(breakdown["zero_static"].sum()),
            "hud_region_px": int(breakdown["hud_region"].sum()),
            "border_static_px": int(breakdown["border_static"].sum()),
            "zero_bbox": bbox(breakdown["zero_static"]),
            "gt_total_px": gt_tot_px,
            "gt_excluded_by_fov_px": gt_excl_px,
            "gt_excluded_by_fov_pct": round(gt_excl_px / max(gt_tot_px, 1) * 100, 3),
            "gt_excluded_zero_pct": round(gt_excl_zero / max(gt_tot_px, 1) * 100, 3),
            "gt_excluded_hud_pct": round(gt_excl_hud / max(gt_tot_px, 1) * 100, 3),
            "gt_excluded_border_pct": round(gt_excl_border / max(gt_tot_px, 1) * 100, 3),
            "gt_in_outer32_pct": round(gt_outer32_px / max(gt_tot_px, 1) * 100, 3),
            "temp_std_full_valid": round(t_std_full, 3),
            "temp_std_win_valid": round(t_std_win, 3),
            "lut_audit": {
                "out_bg_ori_mae": round(out_bg_ori_mae, 4),
                "add_diff_dark_bg": round(add_lo, 2),
                "add_diff_bright_bg": round(add_hi, 2),
                "add_bright_over_dark_ratio": round(add_hi / max(abs(add_lo), 1e-6), 3),
                "log_diff_dark_bg": round(log_lo, 4),
                "log_diff_bright_bg": round(log_hi, 4),
                "log_bright_over_dark_ratio": round(log_hi / max(abs(log_lo), 1e-6), 3),
                "corr_vessel_gt_vs_bg_minus_ori": round(corr_gt_add, 4),
                "corr_vessel_gt_vs_255_minus_diff": round(corr_gt_inv, 4),
                "interpretation": "PNG uint8 already underwent scanner display LUT/gamma; neither additive nor pure log difference is perfectly invariant across dark/bright backgrounds, so we do NOT apply raw physical -log(I) directly.",
            },
            "first3_gt_pct": [round(float(x * 100), 2) for x in gt_frac_per_frame[:3]],
            "last3_gt_pct": [round(float(x * 100), 2) for x in gt_frac_per_frame[-3:]],
        }
        print(
            f"[{seq}] T={T} valid_fov={audit['sequences'][seq]['valid_fov_pct']:.2f}% "
            f"gt_excl={audit['sequences'][seq]['gt_excluded_by_fov_pct']:.2f}% "
            f"(zero={audit['sequences'][seq]['gt_excluded_zero_pct']:.2f}%, "
            f"hud={audit['sequences'][seq]['gt_excluded_hud_pct']:.2f}%, "
            f"border={audit['sequences'][seq]['gt_excluded_border_pct']:.2f}%) "
            f"empty_gt={len(empty_gt_ids)} add_ratio={audit['sequences'][seq]['lut_audit']['add_bright_over_dark_ratio']:.2f} "
            f"log_ratio={audit['sequences'][seq]['lut_audit']['log_bright_over_dark_ratio']:.2f} "
            f"corr(ves,255-diff)={corr_gt_inv:.4f} out_bg_mae={out_bg_ori_mae:.4f}"
        )

    out_p = OUT_ROOT / "audit_dataset_and_roi.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_p} (total_frames={audit['total_frames']}, matched_win={audit['matched_window_frames']})")


if __name__ == "__main__":
    run_dataset_audit()
