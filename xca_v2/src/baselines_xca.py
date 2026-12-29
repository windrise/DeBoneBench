#!/usr/bin/env python3
"""Five training-free XCA coronary angiography debone baselines on all 277 native 512x512 frames.

Baselines (STRICTLY zero GT usage, zero training, continuous output only):
  1. temporal_median         - Pixelwise temporal median across full sequence.
  2. multiscale_darkline     - Exact user spec: radii [3,6,10,16], 8 orientations,
                               min(I_+, I_-) - ori, top-3 orientation mean per scale,
                               max across scales. Soft structural prior only.
  3. vessel_guided_inpaint   - Unsupervised soft vessel probability from darkline prior
                               (no hard gating!) driving multi-scale normalized Gaussian
                               background completion (sigma=5/15).
  4. reg_subtraction         - Unsupervised blank-frame check (logged explicitly); falls
                               back to K=6 temporally-spread vessel-downweighted DIS
                               registered refs with low-freq exposure matching & upper-robust
                               (non-vessel masked / 75th-pct) background estimation.
  5. hybrid_reg_prior_fusion - Combines forward-backward registration confidence, warped
                               non-vessel probability, exposure match consistency, and
                               adaptive spatial fallback (bg_spatial) only where reliable
                               multi-frame observations are absent.

All methods save float16 compressed .npz per sequence with keys:
  - bg_est      (T, 512, 512)
  - signed_res  (T, 512, 512)  = bg_est - ori
  - vessel_cont (T, 512, 512)  = clip(bg_est - ori, 0, 255)
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xca_io import OUT_ROOT, SEQUENCES, load_sequence

RADII = (3, 6, 10, 16)
N_ORIENTS = 8


def load_valid_fov(seq: str) -> np.ndarray:
    p = OUT_ROOT / "masks" / f"{seq}_valid_fov.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Missing valid_fov mask: {p}. Run xca_io.py first.")
    return m > 127


def fill_invalid_fov(img: np.ndarray, valid_fov: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Fill excluded privacy box / HUD / dead borders smoothly from valid FOV only."""
    if np.all(valid_fov):
        return img.astype(np.float32)
    f = img.astype(np.float32)
    w = valid_fov.astype(np.float32)
    num = cv2.GaussianBlur(f * w, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    # Coarse backup for large privacy box corners
    num2 = cv2.GaussianBlur(f * w, (0, 0), sigmaX=24.0, borderType=cv2.BORDER_REFLECT_101)
    den2 = cv2.GaussianBlur(w, (0, 0), sigmaX=24.0, borderType=cv2.BORDER_REFLECT_101)
    fill_coarse = num2 / np.maximum(den2, 1e-4)
    fill_fine = np.where(den > 0.08, num / np.maximum(den, 1e-4), fill_coarse)
    return np.where(valid_fov, f, fill_fine)


def compute_multiscale_darkline_frame(
    ori_u8: np.ndarray,
    valid_fov: np.ndarray,
    base_x: np.ndarray,
    base_y: np.ndarray,
    radii=RADII,
    n_orients=N_ORIENTS,
) -> np.ndarray:
    """Exact spec: min(I_+, I_-) - ori at r in [3,6,10,16], 8 orientations, top-3 mean, max scale."""
    ori_f = fill_invalid_fov(ori_u8, valid_fov, sigma=6.0)
    angles = [k * math.pi / n_orients for k in range(n_orients)]
    cos_a = [math.cos(a) for a in angles]
    sin_a = [math.sin(a) for a in angles]

    best_resp = np.zeros_like(ori_f, dtype=np.float32)
    for r in radii:
        resps = np.empty((n_orients, ori_f.shape[0], ori_f.shape[1]), dtype=np.float32)
        for k in range(n_orients):
            dx = np.float32(r * cos_a[k])
            dy = np.float32(r * sin_a[k])
            ip = cv2.remap(ori_f, base_x + dx, base_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            im = cv2.remap(ori_f, base_x - dx, base_y - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            resps[k] = np.minimum(ip, im) - ori_f
        # Mean of top-3 strongest orientations at this scale
        top3 = np.partition(resps, -3, axis=0)[-3:].mean(axis=0)
        np.maximum(best_resp, top3, out=best_resp)

    best_resp = np.clip(best_resp, 0.0, 255.0)
    best_resp[~valid_fov] = 0.0
    return best_resp


def compute_soft_vessel_prior_and_inpaint(dl_pos: np.ndarray, ori_u8: np.ndarray, valid_fov: np.ndarray):
    """Unsupervised MAD-scaled soft vessel probability + multi-scale normalized Gaussian completion."""
    vals = dl_pos[valid_fov]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma_dl = max(1.4826 * mad, 2.0)

    # Smooth sigmoid soft probability (NO hard binary gate deleting thin branches)
    z = (dl_pos - (med + 1.5 * sigma_dl)) / (1.5 * sigma_dl)
    p_v = 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))
    p_v = p_v.astype(np.float32)
    p_v[~valid_fov] = 0.0

    # Background observation weight: downweight likely vessel pixels smoothly
    w_bg = valid_fov.astype(np.float32) * (np.clip(1.0 - p_v, 0.02, 1.0) ** 2)
    ori_f = ori_u8.astype(np.float32)

    num5 = cv2.GaussianBlur(ori_f * w_bg, (0, 0), sigmaX=5.0, borderType=cv2.BORDER_REFLECT_101)
    den5 = cv2.GaussianBlur(w_bg, (0, 0), sigmaX=5.0, borderType=cv2.BORDER_REFLECT_101)
    num15 = cv2.GaussianBlur(ori_f * w_bg, (0, 0), sigmaX=15.0, borderType=cv2.BORDER_REFLECT_101)
    den15 = cv2.GaussianBlur(w_bg, (0, 0), sigmaX=15.0, borderType=cv2.BORDER_REFLECT_101)

    bg5 = num5 / np.maximum(den5, 1e-4)
    bg15 = num15 / np.maximum(den15, 1e-4)
    alpha5 = np.clip(den5 / 0.35, 0.0, 1.0)
    bg_spatial = alpha5 * bg5 + (1.0 - alpha5) * bg15
    bg_spatial = np.where(valid_fov, bg_spatial, ori_f).astype(np.float32)
    return p_v, bg_spatial


def detect_blank_frames(energies: np.ndarray):
    """Strictly unsupervised blank/low-contrast frame check from darkline mean energy."""
    e_min = float(energies.min())
    e_med = float(np.median(energies))
    e_max = float(energies.max())
    if e_max < 2.0 * max(e_min, 1e-4):
        return [], {"e_min": e_min, "e_med": e_med, "e_max": e_max, "reliable_blank_found": False,
                    "reason": f"max/min energy ratio {e_max/max(e_min,1e-4):.2f} < 2.0; no clearly contrast-free phase"}
    thr = min(0.35 * e_max, e_min + 0.15 * (e_max - e_min))
    blank_ids = [int(i) for i, e in enumerate(energies) if e <= thr]
    reliable = len(blank_ids) >= 3
    return blank_ids, {
        "e_min": round(e_min, 3),
        "e_med": round(e_med, 3),
        "e_max": round(e_max, 3),
        "threshold": round(float(thr), 3),
        "candidate_blank_ids": blank_ids,
        "reliable_blank_found": reliable,
        "reason": "sufficient blank candidates" if reliable else f"only {len(blank_ids)} low-energy frames (<3); fallback to multi-frame registered background",
    }


def select_spread_refs(t: int, T: int, energies: np.ndarray, k_refs: int = 6):
    """Select K temporally spread, lower-energy reference frames avoiding neighbors of t."""
    min_gap = 4 if T >= 14 else 2
    elig = [r for r in range(T) if abs(r - t) >= min_gap]
    if len(elig) < k_refs:
        elig = [r for r in range(T) if r != t]
    if len(elig) <= k_refs:
        return elig

    # Divide sequence into k_refs temporal bins and pick lowest-energy eligible frame per bin
    chosen = []
    edges = np.linspace(0, T, k_refs + 1)
    for b in range(k_refs):
        b0, b1 = int(math.floor(edges[b])), int(math.ceil(edges[b + 1]))
        cand = [r for r in elig if b0 <= r < b1 and r not in chosen]
        if cand:
            chosen.append(min(cand, key=lambda r: float(energies[r])))
    # Fill any empty bin with lowest-energy remaining eligible frames
    rem = sorted([r for r in elig if r not in chosen], key=lambda r: float(energies[r]))
    while len(chosen) < k_refs and rem:
        chosen.append(rem.pop(0))
    return sorted(chosen)


def smooth_exposure_shift(tgt_bg: np.ndarray, ref_bg_w: np.ndarray, mask_w: np.ndarray, sigma: float = 25.0):
    """Low-frequency additive exposure matching shift (safe on display-LUT uint8 PNGs)."""
    diff = (tgt_bg - ref_bg_w) * mask_w
    num = cv2.GaussianBlur(diff, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    den = cv2.GaussianBlur(mask_w, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    return num / np.maximum(den, 1e-4)


def save_method_seq(method: str, seq: str, bg_est: np.ndarray, ori: np.ndarray, meta: dict):
    out_dir = OUT_ROOT / "baselines" / method
    out_dir.mkdir(parents=True, exist_ok=True)
    ori_f = ori.astype(np.float32)
    bg_f = bg_est.astype(np.float32)
    signed_res = bg_f - ori_f
    vessel_cont = np.clip(signed_res, 0.0, 255.0)
    np.savez_compressed(
        out_dir / f"{seq}.npz",
        bg_est=bg_f.astype(np.float16),
        signed_res=signed_res.astype(np.float16),
        vessel_cont=vessel_cont.astype(np.float16),
    )
    meta_path = out_dir / f"{seq}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def run_fast_baselines(seqs):
    """Run temporal_median, multiscale_darkline, and vessel_guided_inpaint on specified sequences."""
    h, w = 512, 512
    base_y, base_x = np.mgrid[0:h, 0:w].astype(np.float32)

    for seq in seqs:
        data = load_sequence(seq)
        ori = data["ori"]
        T = data["num_frames"]
        valid_fov = load_valid_fov(seq)

        # 1. temporal_median
        t0 = time.perf_counter()
        med_bg = np.median(ori.astype(np.float32), axis=0)
        bg_tm = np.broadcast_to(med_bg[None, :, :], (T, h, w)).copy()
        dt_tm = time.perf_counter() - t0
        save_method_seq("temporal_median", seq, bg_tm, ori, {
            "method": "temporal_median", "seq": seq, "num_frames": T,
            "runtime_s": round(dt_tm, 3), "ms_per_frame": round(dt_tm / T * 1000, 2),
        })
        print(f"[{seq}] temporal_median: {dt_tm:.2f}s ({dt_tm/T*1000:.1f} ms/f)", flush=True)

        # 2. multiscale_darkline + 3. vessel_guided_inpaint (reuse exact darkline prior!)
        dl_stack = np.empty((T, h, w), dtype=np.float32)
        bg_dl_stack = np.empty((T, h, w), dtype=np.float32)
        bg_inpaint_stack = np.empty((T, h, w), dtype=np.float32)
        pv_stack = np.empty((T, h, w), dtype=np.float16)

        t_dl = 0.0
        t_inp = 0.0
        energies = np.zeros(T, dtype=np.float32)
        for i in range(T):
            s0 = time.perf_counter()
            dl = compute_multiscale_darkline_frame(ori[i], valid_fov, base_x, base_y)
            t_dl += time.perf_counter() - s0
            dl_stack[i] = dl
            bg_dl_stack[i] = np.clip(ori[i].astype(np.float32) + dl, 0.0, 255.0)
            energies[i] = float(dl[valid_fov].mean())

            s1 = time.perf_counter()
            pv, bg_sp = compute_soft_vessel_prior_and_inpaint(dl, ori[i], valid_fov)
            t_inp += time.perf_counter() - s1
            pv_stack[i] = pv.astype(np.float16)
            bg_inpaint_stack[i] = bg_sp

        save_method_seq("multiscale_darkline", seq, bg_dl_stack, ori, {
            "method": "multiscale_darkline", "seq": seq, "num_frames": T,
            "radii": list(RADII), "n_orients": N_ORIENTS, "top_k_orients": 3,
            "runtime_s": round(t_dl, 3), "ms_per_frame": round(t_dl / T * 1000, 2),
        })
        save_method_seq("vessel_guided_inpaint", seq, bg_inpaint_stack, ori, {
            "method": "vessel_guided_inpaint", "seq": seq, "num_frames": T,
            "prior_reuse": "includes multiscale_darkline time in total_with_prior_s",
            "inpaint_only_s": round(t_inp, 3),
            "runtime_s": round(t_dl + t_inp, 3), "ms_per_frame": round((t_dl + t_inp) / T * 1000, 2),
        })
        # Save cached soft prior + energies for registration baselines
        cache_dir = OUT_ROOT / "baselines" / "_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_dir / f"{seq}_prior.npz", p_v=pv_stack, energies=energies)
        print(
            f"[{seq}] multiscale_darkline: {t_dl:.2f}s ({t_dl/T*1000:.1f} ms/f) | "
            f"vessel_guided_inpaint: +{t_inp:.2f}s (total {t_dl+t_inp:.2f}s) | "
            f"E min/med/max={energies.min():.2f}/{np.median(energies):.2f}/{energies.max():.2f}",
            flush=True,
        )


def run_reg_baselines(seqs):
    """Run reg_subtraction and hybrid_reg_prior_fusion reusing DIS flow and cached priors."""
    h, w = 512, 512
    base_y, base_x = np.mgrid[0:h, 0:w].astype(np.float32)

    for seq in seqs:
        t_seq0 = time.perf_counter()
        data = load_sequence(seq)
        ori = data["ori"]
        T = data["num_frames"]
        valid_fov = load_valid_fov(seq)
        valid_f32 = valid_fov.astype(np.float32)

        cache = np.load(OUT_ROOT / "baselines" / "_cache" / f"{seq}_prior.npz")
        pv_all = cache["p_v"].astype(np.float32)
        energies = cache["energies"].astype(np.float32)
        bg_sp_all = np.load(OUT_ROOT / "baselines" / "vessel_guided_inpaint" / f"{seq}.npz")["bg_est"].astype(np.float32)
        inpaint_meta = json.loads((OUT_ROOT / "baselines" / "vessel_guided_inpaint" / f"{seq}_meta.json").read_text())

        # Unsupervised blank-frame audit
        blank_ids, blank_info = detect_blank_frames(energies)
        use_blank = blank_info["reliable_blank_found"]

        # Vessel-downweighted uint8 proxy for DIS registration (no dark vessel/catheter drag)
        proxy_u8 = np.clip(bg_sp_all, 0, 255).astype(np.uint8)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

        bg_reg_out = np.empty((T, h, w), dtype=np.float32)
        bg_hyb_out = np.empty((T, h, w), dtype=np.float32)
        alpha_temp_means = []
        reg_time = 0.0
        hyb_extra_time = 0.0
        ori_f_all = ori.astype(np.float32)

        for t in range(T):
            s0 = time.perf_counter()
            if use_blank:
                # Still spread among blank frames if many exist
                refs = [r for r in blank_ids if r != t][:6]
            else:
                refs = select_spread_refs(t, T, energies, k_refs=6)

            tgt_proxy = proxy_u8[t]
            tgt_bg = bg_sp_all[t]
            warped_oris_reg = []
            warped_nonvess_reg = []
            num_hyb = np.zeros((h, w), dtype=np.float32)
            den_hyb = np.zeros((h, w), dtype=np.float32)
            bwd_time_t = 0.0

            for r in refs:
                ref_proxy = proxy_u8[r]
                # Forward flow: maps target pixel (x,y) -> ref pixel (x+u, y+v)
                f_fwd = dis.calc(tgt_proxy, ref_proxy, None)
                mx = base_x + f_fwd[:, :, 0]
                my = base_y + f_fwd[:, :, 1]
                in_bounds = (mx >= 0.0) & (mx <= w - 1.0) & (my >= 0.0) & (my <= h - 1.0)

                valid_w = cv2.remap(valid_f32, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                valid_w = (valid_w > 0.5) & in_bounds & valid_fov
                vf_w = valid_w.astype(np.float32)

                ori_w = cv2.remap(ori_f_all[r], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                bg_w = cv2.remap(bg_sp_all[r], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                pv_w = cv2.remap(pv_all[r], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

                d_exp = smooth_exposure_shift(tgt_bg, bg_w, vf_w, sigma=25.0)
                ori_w_exp = np.clip(ori_w + d_exp, 0.0, 255.0)
                warped_oris_reg.append(ori_w_exp)
                warped_nonvess_reg.append(valid_w & (pv_w < 0.35))

                # Hybrid extra step: reverse flow for forward-backward consistency
                sb = time.perf_counter()
                f_bwd = dis.calc(ref_proxy, tgt_proxy, None)
                fbx = cv2.remap(f_bwd[:, :, 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fby = cv2.remap(f_bwd[:, :, 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fb_err2 = (f_fwd[:, :, 0] + fbx) ** 2 + (f_fwd[:, :, 1] + fby) ** 2
                w_reg = np.exp(-fb_err2 / (2.5 ** 2))
                w_novess = np.clip(1.0 - pv_w, 0.01, 1.0) ** 2
                res_bg = np.abs(tgt_bg - (bg_w + d_exp))
                w_exp = np.exp(-((res_bg / 12.0) ** 2))
                wr = vf_w * w_reg * w_novess * w_exp
                num_hyb += wr * ori_w_exp
                den_hyb += wr
                bwd_time_t += time.perf_counter() - sb

            # reg_subtraction robust aggregation:
            # weighted median proxy using non-vessel mask if >=2 refs valid, else 75th-pct across refs
            stack_o = np.stack(warped_oris_reg, axis=0)      # (K, H, W)
            stack_m = np.stack(warped_nonvess_reg, axis=0)   # (K, H, W) bool
            cnt_m = stack_m.sum(axis=0)
            p75_all = np.percentile(stack_o, 75.0, axis=0).astype(np.float32)
            # Masked mean over clean non-vessel warped refs when available (fast & unbiased)
            masked_sum = (stack_o * stack_m.astype(np.float32)).sum(axis=0)
            clean_mean = masked_sum / np.maximum(cnt_m.astype(np.float32), 1.0)
            bg_reg = np.where(cnt_m >= 2, clean_mean, p75_all)
            bg_reg_out[t] = np.where(valid_fov, bg_reg, ori_f_all[t])

            # hybrid_reg_prior_fusion: adaptive spatial fallback only when reliable temporal weight is low
            sb2 = time.perf_counter()
            alpha_temp = den_hyb / (den_hyb + 0.6)
            bg_temp = num_hyb / np.maximum(den_hyb, 1e-6)
            bg_hyb = alpha_temp * bg_temp + (1.0 - alpha_temp) * tgt_bg
            bg_hyb_out[t] = np.where(valid_fov, bg_hyb, ori_f_all[t])
            alpha_temp_means.append(float(alpha_temp[valid_fov].mean()))
            bwd_time_t += time.perf_counter() - sb2

            dt_t = time.perf_counter() - s0
            reg_time += max(dt_t - bwd_time_t, 0.0)
            hyb_extra_time += bwd_time_t

        prior_s = float(inpaint_meta["runtime_s"])
        save_method_seq("reg_subtraction", seq, bg_reg_out, ori, {
            "method": "reg_subtraction", "seq": seq, "num_frames": T,
            "blank_frame_audit": blank_info,
            "strategy": "blank_frames_registered" if use_blank else "robust_multiframe_spread_refs_K6",
            "reg_only_s": round(reg_time, 3),
            "runtime_s": round(prior_s + reg_time, 3),
            "ms_per_frame": round((prior_s + reg_time) / T * 1000, 2),
        })
        save_method_seq("hybrid_reg_prior_fusion", seq, bg_hyb_out, ori, {
            "method": "hybrid_reg_prior_fusion", "seq": seq, "num_frames": T,
            "blank_frame_audit": blank_info,
            "mean_temporal_alpha_valid": round(float(np.mean(alpha_temp_means)), 4),
            "min_temporal_alpha_valid": round(float(np.min(alpha_temp_means)), 4),
            "extra_fb_fusion_s": round(hyb_extra_time, 3),
            "runtime_s": round(prior_s + reg_time + hyb_extra_time, 3),
            "ms_per_frame": round((prior_s + reg_time + hyb_extra_time) / T * 1000, 2),
        })
        wall = time.perf_counter() - t_seq0
        print(
            f"[{seq}] reg_subtraction: {reg_time:.2f}s (+prior {prior_s:.2f}s) | "
            f"hybrid: +{hyb_extra_time:.2f}s | wall={wall:.2f}s | "
            f"blank={use_blank} | mean_alpha_temp={np.mean(alpha_temp_means):.3f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["fast", "reg", "all"], default="all")
    parser.add_argument("--seqs", nargs="+", default=SEQUENCES)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(args.threads)

    if args.stage in ("fast", "all"):
        run_fast_baselines(args.seqs)
    if args.stage in ("reg", "all"):
        run_reg_baselines(args.seqs)


if __name__ == "__main__":
    main()
