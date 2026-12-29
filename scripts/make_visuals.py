#!/usr/bin/env python3
"""Generate publication-quality benchmark comparison figures and copy to artifact directory."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

BASE = Path(__file__).resolve().parent.parent
FIG_DIR = BASE / "figures"
IMG_SIZE = 1024


def load_gray_1024(p: Path) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Missing image: {p}")
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def build_cxr_comparison(
    dataset_label: str,
    ds_key: str,
    cxr_dir: Path,
    gt_dir: Path,
    out_root: Path,
    files: list[str],
    results: dict,
    out_path: Path,
):
    bsdiff_key = next(
        (k for k in results[ds_key].keys() if k.startswith("BS-Diff_") and k.endswith("_S2")),
        "BS-Diff_DDIM15_S2",
    )
    bsdiff_label = bsdiff_key.replace("_S2", " S2").replace("_", " ")

    cols = [
        ("Original CXR", "Original_CXR", None),
        ("GT DES", None, None),
        ("DeBoneDiT", "DeBoneDiT", out_root / "debonedit"),
        ("GL-LCM (Fusion)", "GL-LCM_Fusion", out_root / "gl_lcm" / "Fusion_BS"),
        ("ResNet-BS", "ResNet-BS", out_root / "resnet_bs"),
        (bsdiff_label, bsdiff_key, out_root / "bs_diff" / "stage2"),
    ]

    n_cases = len(files)
    fig = plt.figure(figsize=(18.6, 6.2 * n_cases + 1.0), dpi=180, facecolor="white")
    outer = gridspec.GridSpec(
        n_cases * 2,
        len(cols) + 1,
        width_ratios=[1, 1, 1, 1, 1, 1, 0.055],
        height_ratios=[1, 0.88] * n_cases,
        wspace=0.05,
        hspace=0.22,
        left=0.04,
        right=0.945,
        top=0.93,
        bottom=0.025,
    )

    fig.suptitle(
        f"{dataset_label} — Bone Suppression Visual Comparison & |Pred - GT| Error Heatmaps",
        fontsize=17,
        fontweight="bold",
        y=0.972,
    )

    im_heat = None
    for ci, fname in enumerate(files):
        cxr_u8 = load_gray_1024(cxr_dir / fname)
        gt_u8 = load_gray_1024(gt_dir / fname)
        row_img = ci * 2
        row_err = ci * 2 + 1

        for j, (label, metric_key, pdir) in enumerate(cols):
            ax = fig.add_subplot(outer[row_img, j])
            if j == 0:
                img = cxr_u8
            elif j == 1:
                img = gt_u8
            else:
                img = load_gray_1024(pdir / fname)

            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.8)

            if ci == 0:
                ax.set_title(label, fontsize=12.5, fontweight="bold", pad=8)

            if metric_key and metric_key in results[ds_key] and fname in results[ds_key][metric_key]["per_image"]:
                m = results[ds_key][metric_key]["per_image"][fname]
                sub = f"PSNR {m['PSNR']:.2f} | LPIPS {m['LPIPS']:.3f} | BSR {m['BSR']:.1f}%"
                ax.set_xlabel(sub, fontsize=8.4, labelpad=3, color="#222222")
            elif j == 1:
                ax.set_xlabel("Ground Truth Soft Tissue", fontsize=8.4, labelpad=3, color="#555555")

            if j == 0:
                ax.set_ylabel(f"Case: {fname}\n(Grayscale)", fontsize=10.5, fontweight="bold", labelpad=6)

            # Error heatmap row
            ax_e = fig.add_subplot(outer[row_err, j])
            if j == 1:
                ax_e.set_facecolor("#F5F6F8")
                ax_e.text(
                    0.5, 0.5,
                    "Reference GT\n(Zero Residual)",
                    ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="#4A5568",
                    transform=ax_e.transAxes,
                )
                ax_e.set_xticks([])
                ax_e.set_yticks([])
                for sp in ax_e.spines.values():
                    sp.set_edgecolor("#CBD5E0")
                    sp.set_linewidth(0.8)
            else:
                diff = np.abs(img.astype(np.float32) - gt_u8.astype(np.float32))
                im_heat = ax_e.imshow(diff, cmap="inferno", vmin=0, vmax=60)
                ax_e.set_xticks([])
                ax_e.set_yticks([])
                for sp in ax_e.spines.values():
                    sp.set_edgecolor("#CCCCCC")
                    sp.set_linewidth(0.8)
                mae = float(diff.mean())
                if j == 0:
                    ax_e.set_xlabel(f"|CXR - GT|  MAE={mae:.1f}", fontsize=8.4, labelpad=3, color="#222222")
                    ax_e.set_ylabel(f"|Error| Map\n[0, 60]/255", fontsize=10.0, fontweight="bold", labelpad=6)
                else:
                    ax_e.set_xlabel(f"MAE={mae:.1f} / 255", fontsize=8.4, labelpad=3, color="#222222")

        # Shared colorbar per case error row
        cax = fig.add_subplot(outer[row_err, len(cols)])
        cb = fig.colorbar(im_heat, cax=cax)
        cb.set_label("|Pred - GT| (u8)", fontsize=9)
        cb.set_ticks([0, 15, 30, 45, 60])
        cb.ax.tick_params(labelsize=8.5)

    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[Visual] Saved {out_path}")


def build_rpca_comparison(rpca_json: dict, out_path: Path):
    seqs = sorted(rpca_json["sequences"].keys())
    fig, axes = plt.subplots(len(seqs), 4, figsize=(14.5, 3.85 * len(seqs) + 0.9), dpi=180, facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.915, bottom=0.025, wspace=0.06, hspace=0.22)
    fig.suptitle(
        "RPCA-UNet Dynamic XCA Layer Separation (Best Frame per Peak-Contrast 20-Frame Window)",
        fontsize=15.5,
        fontweight="bold",
        y=0.968,
    )
    col_titles = [
        "Original XCA Frame",
        "Low-Rank Background (L)",
        "Extracted Vessel (1 - S)",
        "GT Vessel Mask",
    ]
    data_root = BASE / "datasets/RPCA_XCA_test"
    pred_root = BASE / "outputs/rpca_unet"

    for r, seq in enumerate(seqs):
        info = rpca_json["sequences"][seq]
        idx = int(info["best_proc_frame_idx"])
        win = info.get("eval_frame_range", [0, 19])
        ori_p = data_root / seq / f"ori_{idx + 1}.png"
        gt_p = data_root / seq / f"vessel_{idx + 1}.png"
        bg_p = pred_root / seq / "background_pred" / f"bg{idx}.png"
        ves_p = pred_root / seq / "vessel_pred" / f"output{idx}.png"

        imgs = [
            cv2.resize(cv2.imread(str(ori_p), 0), (512, 512)),
            cv2.resize(cv2.imread(str(bg_p), 0), (512, 512)),
            cv2.resize(cv2.imread(str(ves_p), 0), (512, 512)),
            cv2.resize(cv2.imread(str(gt_p), 0), (512, 512)),
        ]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=12, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(
                    f"{seq}\nf{idx} (win {win[0]}..{win[1]})",
                    fontsize=10.5,
                    fontweight="bold",
                    labelpad=8,
                )
            if c == 2:
                ax.set_xlabel(
                    f"Best Vessel F1={info['best_proc_frame_vessel_f1']:.3f} | Macro F1={info['best_proc_frame_macro_f1']:.3f}",
                    fontsize=8.8,
                    labelpad=4,
                    color="#1A202C",
                )
            elif c == 0:
                ax.set_xlabel(
                    f"Window mean Vessel F1={info['proc_only_vessel_f1']:.3f} ({info['s_per_processed_frame']:.1f}s/f)",
                    fontsize=8.6,
                    labelpad=4,
                    color="#4A5568",
                )
            elif c == 3:
                gt_frac = float((im > 0).mean() * 100.0)
                ax.set_xlabel(f"Vessel area: {gt_frac:.2f}%", fontsize=8.6, labelpad=4, color="#4A5568")

    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[Visual] Saved {out_path}")


def build_pareto(results: dict, out_path: Path):
    ms = results["model_stats"]
    tm = results["timings"]
    lung_seg_p = BASE / "outputs/gl_lcm_lung_seg_timing.json"
    szch_seg_s = json.loads(lung_seg_p.read_text())["datasets"]["szch"]["mean_s"] if lung_seg_p.exists() else 0.806
    lung_seg_m = json.loads(lung_seg_p.read_text()).get("params_m", 25.821) if lung_seg_p.exists() else 25.821

    bsdiff_key = next(
        (k for k in results["szch"].keys() if k.startswith("BS-Diff_") and k.endswith("_S2")),
        "BS-Diff_DDIM15_S2",
    )

    params = {
        "ResNet-BS": ms["resnet_bs"]["trained_network_nonEqualised.tar"]["params_m"],
        "DeBoneDiT": ms["debonedit"]["szch_dae"]["params_m"] + ms["debonedit"]["szch_dit"]["params_m"],
        "BS-Diff": ms["bs_diff"]["stage1_unet"]["params_m"] + ms["bs_diff"]["stage2_ae"]["params_m"],
        "GL-LCM": ms["gl_lcm"]["szch_vqgan"]["params_m"] + ms["gl_lcm"]["szch_unet"]["params_m"],
        "GL-LCM (+seg)": ms["gl_lcm"]["szch_vqgan"]["params_m"] + ms["gl_lcm"]["szch_unet"]["params_m"] + lung_seg_m,
    }

    # Left panel: PSNR vs Params (SZCH-X-Rays)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=180, facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.84, bottom=0.145, wspace=0.25)
    fig.suptitle(
        "Debone Benchmark: Quality vs. Model Size & CPU vs. A800 GPU Latency",
        fontsize=15.5,
        fontweight="bold",
        y=0.955,
    )

    # Measured CPU Subset (N=3)
    meas_pts = [
        ("ResNet-BS\n(JSRT zero-shot)", params["ResNet-BS"], results["szch"]["ResNet-BS"]["summary"]["PSNR"]["mean"], results["szch"]["ResNet-BS"]["summary"]["LPIPS"]["mean"], (-12, 22), "#718096"),
        ("DeBoneDiT\n(50-step)", params["DeBoneDiT"], results["szch"]["DeBoneDiT"]["summary"]["PSNR"]["mean"], results["szch"]["DeBoneDiT"]["summary"]["LPIPS"]["mean"], (-105, 16), "#2B6CB0"),
        ("BS-Diff\n(DDIM-15 S2)", params["BS-Diff"], results["szch"][bsdiff_key]["summary"]["PSNR"]["mean"], results["szch"][bsdiff_key]["summary"]["LPIPS"]["mean"], (-115, -18), "#DD6B20"),
        ("GL-LCM*\n(Fusion, 50-step)", params["GL-LCM"], results["szch"]["GL-LCM_Fusion"]["summary"]["PSNR"]["mean"], results["szch"]["GL-LCM_Fusion"]["summary"]["LPIPS"]["mean"], (-125, -4), "#2F855A"),
    ]
    # Official Paper Unified-Split Full-Set (N=75, DeBoneDiT Table 1)
    paper_pts = [
        ("DeBoneDiT (Paper)", 72.8, 29.620, 0.078, (-115, -42), "#2B6CB0"),
        ("BS-Diff (Paper)", 254.7, 27.897, 0.189, (-45, -48), "#DD6B20"),
        ("GL-LCM (Paper)", 436.9, 28.126, 0.093, (-88, 26), "#2F855A"),
    ]

    for lbl, x, y, lp, off, col in meas_pts:
        ax1.scatter(x, y, s=165, color=col, edgecolor="white", linewidth=1.6, zorder=5, marker="o")
        ax1.annotate(
            f"{lbl}\n{y:.2f} dB | LPIPS {lp:.3f}",
            (x, y), xytext=off, textcoords="offset points",
            fontsize=8.2, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92, lw=0.9),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.75),
        )

    for lbl, x, y, lp, off, col in paper_pts:
        ax1.scatter(x, y, s=150, color="white", edgecolor=col, linewidth=2.2, zorder=4, marker="^")
        ax1.annotate(
            f"{lbl}\n{y:.2f} dB | LPIPS {lp:.3f}",
            (x, y), xytext=off, textcoords="offset points",
            fontsize=8.0, color="#2D3748",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F7FAFC", ec=col, alpha=0.92, lw=0.8, ls="--"),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, ls="--", alpha=0.7),
        )

    # Connect DeBoneDiT / BS-Diff / GL-LCM paper vs measured lightly
    for (p_lbl, px, py, *_), (m_lbl, mx, my, *_) in [
        (paper_pts[0], meas_pts[1]),
        (paper_pts[1], meas_pts[2]),
        (paper_pts[2], meas_pts[3]),
    ]:
        ax1.plot([px, mx], [py, my], linestyle=":", color="#A0AEC0", linewidth=1.0, zorder=2)

    ax1.set_xscale("log")
    ax1.set_xlim(0.7, 900)
    ax1.set_ylim(21.2, 36.2)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35, color="#CBD5E0")
    ax1.set_xlabel("Model Parameters (Millions, log scale)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("SZCH-X-Rays PSNR (dB) ↑", fontsize=11, fontweight="bold")
    ax1.set_title("Quality vs. Parameters (SZCH-X-Rays)", fontsize=12.5, fontweight="bold", pad=10)

    # Manual legend handles
    h_meas = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4A5568", markersize=9.5, label="Measured CPU Subset (N=3)")
    h_pap = plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#4A5568", markeredgewidth=2.0, markersize=9.5, label="Paper Full-Set Ref (N=75, A800)")
    ax1.legend(handles=[h_meas, h_pap], loc="lower right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E0")
    ax1.text(
        0.015, 0.02,
        "*GL-LCM 2024 ckpt predates 2025 SZCH split\n (see report for potential overlap caveat)",
        transform=ax1.transAxes, fontsize=7.6, color="#9B2C2C",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FEB2B2", lw=0.7),
    )

    # Right panel: Latency Comparison (log scale)
    labels = [
        "ResNet-BS\n(SZCH, bs=1)",
        "RPCA-UNet\n(XCA, per frame)",
        "DeBoneDiT\n(JSRT, w=1.0, 50 NFE)",
        "BS-Diff\n(DDIM-15 + S2)",
        "GL-LCM\n(50-step + seg)",
        "DeBoneDiT\n(SZCH, w=1.5, 100 NFE)",
        "BS-Diff\n(DDPM-1000 extrap.)",
    ]
    cpu_times = [
        tm["resnet_bs_szch"]["mean_total_s"],
        tm["rpca_unet"]["summary"]["mean_s_per_processed_frame"],
        tm["debonedit_jsrt"]["mean_total_s"],
        tm["bs_diff_szch"]["mean_total_s"],
        tm["gl_lcm_szch"]["mean_total_model_s"] + szch_seg_s,
        tm["debonedit_szch"]["mean_total_s"],
        tm["bs_diff_szch"]["extrapolated_ddpm1000_total_s"],
    ]
    gpu_times = [
        None,
        None,
        3.4,
        None,
        8.7,
        3.4,
        110.5,
    ]
    y_pos = np.arange(len(labels))
    bar_h = 0.36

    cpu_colors = ["#4A5568", "#805AD5", "#3182CE", "#DD6B20", "#2F855A", "#2B6CB0", "#C53030"]
    bars_cpu = ax2.barh(y_pos + bar_h / 2, cpu_times, height=bar_h, color=cpu_colors, alpha=0.92, edgecolor="white", label="4-core CPU (Measured / Calib.)")
    for idx_b, g in enumerate(gpu_times):
        if g is not None:
            ax2.barh(y_pos[idx_b] - bar_h / 2, g, height=bar_h, color="#00B5D8", alpha=0.82, edgecolor="white", hatch="//", label="A800 GPU (Paper Ref.)" if idx_b == 2 else "")

    for idx_b, v in enumerate(cpu_times):
        txt = f"{v:,.0f}s ({v/3600:.2f}h)" if v >= 3600 else (f"{v:.2f}s" if v < 10 else f"{v:.1f}s")
        ax2.text(v * 1.18, y_pos[idx_b] + bar_h / 2, txt, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1A202C")
    for idx_b, g in enumerate(gpu_times):
        if g is not None:
            ax2.text(g * 1.18, y_pos[idx_b] - bar_h / 2, f"{g:.1f}s", va="center", ha="left", fontsize=7.8, color="#0987A0", fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(0.7, 900000)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.grid(True, axis="x", which="both", linestyle="--", alpha=0.35, color="#CBD5E0")
    ax2.set_xlabel("Latency per Image / Frame (seconds, log scale)", fontsize=11, fontweight="bold")
    ax2.set_title("Inference Latency: 4-Core CPU vs. A800 GPU Ref.", fontsize=12.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[Visual] Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate DeBoneBench comparison figures.")
    parser.add_argument("--copy_to", type=Path, default=None, help="Optional directory to copy generated PNGs into.")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((BASE / "outputs/benchmark_results.json").read_text())
    rpca_json = json.loads((BASE / "outputs/rpca_unet/rpca_unet_results.json").read_text())

    p_szch = FIG_DIR / "szch_comparison.png"
    p_jsrt = FIG_DIR / "jsrt_comparison.png"
    p_rpca = FIG_DIR / "rpca_unet_comparison.png"
    p_pareto = FIG_DIR / "benchmark_pareto.png"

    build_cxr_comparison(
        "SZCH-X-Rays Test Set (Shared Subset, N=3)",
        "szch",
        BASE / "datasets/SZCH-X-Rays_testset/CXR",
        BASE / "datasets/SZCH-X-Rays_testset/BS",
        BASE / "outputs/szch",
        results["szch_subset_files"],
        results,
        p_szch,
    )
    build_cxr_comparison(
        "JSRT Dataset (Shared Subset, N=3)",
        "jsrt",
        BASE / "datasets/JSRTnew-241/JSRTnew-241/CXR",
        BASE / "datasets/JSRTnew-241/JSRTnew-241/BS",
        BASE / "outputs/jsrt",
        results["jsrt_subset_files"],
        results,
        p_jsrt,
    )
    build_rpca_comparison(rpca_json, p_rpca)
    build_pareto(results, p_pareto)

    if args.copy_to is not None:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for src in (p_szch, p_jsrt, p_rpca, p_pareto):
            dst = args.copy_to / src.name
            shutil.copy2(src, dst)
            print(f"[Visual] Copied -> {dst} ({dst.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
