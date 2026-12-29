#!/usr/bin/env python3
"""Unit test verifying corrected skeleton-based thin-centerline recall vs old boundary-band metric.

Constructs a 128x128 synthetic wide straight horizontal trunk (width=12px, x in [10,118), y in [40,52))
plus a narrow vertical side branch (width=3px, x in [63,66), y in [52,100)).
Asserts mathematical properties across 4 cases and writes JSON + 4-panel diagnostic PNG.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_xca import compute_thin_centerline_recalls, precompute_gt_geometry  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def make_label_panel(title: str, canvas: np.ndarray, scale: int = 3) -> np.ndarray:
    up = cv2.resize(canvas, (canvas.shape[1] * scale, canvas.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    hdr = np.full((34, up.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(hdr, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([hdr, up])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h, w = 128, 128
    region = np.ones((h, w), dtype=bool)

    gt = np.zeros((h, w), dtype=np.uint8)
    gt[40:52, 10:118] = 255   # wide trunk (width=12 px)
    gt[52:100, 63:66] = 255   # narrow branch (width=3 px)
    gt_geom = precompute_gt_geometry(gt, max_radius=2.0)

    thin_cl = gt_geom["thin_cl_full"]
    band = gt_geom["boundary_band_full"]

    trunk_thin_px = int(thin_cl[40:52, :].sum())
    branch_thin_px = int(thin_cl[52:100, :].sum())
    trunk_band_px = int(band[40:52, :].sum())
    branch_band_px = int(band[52:100, :].sum())

    # Geometry assertions
    assert trunk_thin_px == 0, f"Expected 0 trunk pixels in thin_cl, got {trunk_thin_px}"
    assert branch_thin_px == 46, f"Expected 46 branch pixels in thin_cl, got {branch_thin_px}"
    assert trunk_band_px > 400, f"Expected old boundary band to contain >400 trunk pixels, got {trunk_band_px}"

    # Case A: trunk only (misses entire narrow branch)
    pred_a = np.zeros((h, w), dtype=bool)
    pred_a[40:52, 10:118] = True
    res_a = compute_thin_centerline_recalls(gt_geom, pred_a, region, tol_px=2.0)
    assert res_a["thin_cl_recall_strict"] == 0.0, res_a
    assert res_a["thin_cl_recall_tol2px"] < 0.06, res_a
    assert res_a["gt_boundary_band_recall"] > 0.70, res_a

    # Case B: trunk + narrow branch shifted +2px right (x in [65, 68), so centerline x=64 is 1px outside pred)
    pred_b = pred_a.copy()
    pred_b[52:100, 65:68] = True
    res_b = compute_thin_centerline_recalls(gt_geom, pred_b, region, tol_px=2.0)
    assert res_b["thin_cl_recall_strict"] == 0.0, res_b
    assert res_b["thin_cl_recall_tol2px"] == 1.0, res_b

    # Case C: perfect prediction
    pred_c = gt > 0
    res_c = compute_thin_centerline_recalls(gt_geom, pred_c, region, tol_px=2.0)
    assert res_c["thin_cl_recall_strict"] == 1.0, res_c
    assert res_c["thin_cl_recall_tol2px"] == 1.0, res_c
    assert res_c["gt_boundary_band_recall"] == 1.0, res_c

    # Case D: wide trunk only GT (empty thin_cl denominator -> None/NA)
    gt_d = np.zeros((h, w), dtype=np.uint8)
    gt_d[40:52, 10:118] = 255
    gt_d_geom = precompute_gt_geometry(gt_d, max_radius=2.0)
    res_d = compute_thin_centerline_recalls(gt_d_geom, gt_d > 0, region, tol_px=2.0)
    assert res_d["n_thin_cl_px"] == 0, res_d
    assert res_d["thin_cl_recall_strict"] is None, res_d
    assert res_d["thin_cl_recall_tol2px"] is None, res_d

    def r4(d):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    report = {
        "synthetic_shape": [h, w],
        "wide_trunk": "y=[40,52), x=[10,118), width=12px",
        "narrow_branch": "y=[52,100), x=[63,66), width=3px",
        "geometry_audit": {
            "skel_total_px": int(gt_geom["skel_full"].sum()),
            "thin_cl_total_px": int(thin_cl.sum()),
            "thin_cl_in_trunk_px": trunk_thin_px,
            "thin_cl_in_branch_px": branch_thin_px,
            "old_boundary_band_total_px": int(band.sum()),
            "old_boundary_band_in_trunk_px": trunk_band_px,
            "old_boundary_band_in_branch_px": branch_band_px,
        },
        "cases": {
            "A_pred_trunk_only": r4(res_a),
            "B_pred_branch_shifted_plus2px": r4(res_b),
            "C_pred_perfect": r4(res_c),
            "D_gt_wide_trunk_only_NA": r4(res_d),
        },
        "all_assertions_passed": True,
    }
    json_path = OUT_DIR / "thin_branch_unit_test.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build 4-panel visual diagnostic PNG (BGR)
    gt_b = gt > 0
    # Panel 1: Old boundary band (amber) overlaid on GT (gray)
    p1 = np.zeros((h, w, 3), dtype=np.uint8)
    p1[gt_b] = (110, 110, 110)
    p1[band] = (30, 165, 255)  # orange/amber: trunk rim contamination!
    # Panel 2: Corrected skeleton thin centerline (green) overlaid on GT (gray) + trunk skeleton (cyan)
    p2 = np.zeros((h, w, 3), dtype=np.uint8)
    p2[gt_b] = (110, 110, 110)
    p2[gt_geom["skel_full"] & ~thin_cl] = (230, 200, 40)  # cyan: thick-trunk skeleton (r > 2)
    p2[thin_cl] = (70, 235, 80)  # bright green: thin centerline (r <= 2)
    # Panel 3: Case A pred (blue) vs missed thin centerline (red)
    p3 = np.zeros((h, w, 3), dtype=np.uint8)
    p3[gt_b] = (70, 70, 70)
    p3[pred_a] = (230, 160, 40)
    p3[thin_cl & ~pred_a] = (50, 50, 245)  # red missed
    # Panel 4: Case B pred shifted +2px (blue) vs thin centerline (yellow = within 2px tol, missed strictly)
    p4 = np.zeros((h, w, 3), dtype=np.uint8)
    p4[gt_b] = (70, 70, 70)
    p4[pred_b] = (230, 160, 40)
    p4[thin_cl] = (40, 225, 245)  # yellow: tol2px hit, strict miss

    row = np.hstack([
        make_label_panel(f"Old Band (trunk={trunk_band_px}px)", p1),
        make_label_panel(f"New ThinCL (trunk={trunk_thin_px}, br={branch_thin_px})", p2),
        make_label_panel(f"A: Strict={res_a['thin_cl_recall_strict']:.2f} Tol={res_a['thin_cl_recall_tol2px']:.2f}", p3),
        make_label_panel(f"B: Strict={res_b['thin_cl_recall_strict']:.2f} Tol={res_b['thin_cl_recall_tol2px']:.2f}", p4),
    ])
    png_path = OUT_DIR / "thin_branch_unit_test.png"
    cv2.imwrite(str(png_path), row)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved {json_path} and {png_path}")


if __name__ == "__main__":
    main()
