"""Estimate a display-gray background from the original XCA sequence only.

Common image plus a low-rank model of changes. Dark outliers have less
influence. A negative residual is retained for inspection of ghosting.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from xca_multiframe_repair import read_series, field

cv2.setNumThreads(1)


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0,0), sigma, borderType=cv2.BORDER_REPLICATE)


def estimate(x, rank=3, iterations=5):
    if (x.ndim != 3 or x.dtype != np.uint8 or len(x) < 3 or
            not 0 <= rank < len(x) or iterations < 1):
        raise ValueError('expected a uint8 sequence with more frames than modes')
    valid = field(x)
    if not valid.any():
        raise ValueError('no valid field')
    # Joint temporal basis on a regular sample, fitted to all pixels.
    # Cap bright as well as dark discrepancies to bound the influence of motion.
    mat = x.reshape(len(x), -1).astype(np.float32)
    center = np.median(mat, axis=0).astype(np.float32)
    changes = mat - center
    selected = np.flatnonzero(valid.ravel())[::5]
    proj = np.zeros_like(changes)
    for _ in range(iterations):
        latent = changes - proj
        np.clip(latent, -5., 12., out=latent)
        latent += proj
        avg = latent.mean(axis=0)
        latent -= avg
        sample = latent[:,selected]
        if rank:
            basis = np.linalg.eigh(sample @ sample.T)[1][:,-rank:]
            proj = basis @ (basis.T @ latent)
            proj += avg
        else:
            proj[:] = avg
    raw = (proj - changes).reshape(x.shape)
    # Estimate residual exposure differences without following dark vessels.
    for j, diff in enumerate(raw):
        wt = valid.astype('float32')/(1+(diff/6.)**2)
        drift = smooth(diff*wt, 14) / np.maximum(1.e-4, smooth(wt, 14))
        raw[j] = np.where(valid, diff-drift, 0)
    return np.clip(x+raw,0,255)-x


def run(sequence, out):
    x = read_series(sequence)
    residual = estimate(x, rank=min(3,len(x)-2))
    if not np.isfinite(residual).all():
        raise ValueError('non-finite residual')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as file:
        np.savez(file, frame_ids=np.arange(len(x)), signed=residual.astype('float16'),
                 valid=field(x), sequence=sequence.name)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('sequences',nargs='+')
    a = p.parse_args()
    for seq in a.sequences:
        run(a.raw/seq,a.out/(seq+'.npz'))
        print('DONE',seq,flush=True)
