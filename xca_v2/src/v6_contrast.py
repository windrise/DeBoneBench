"""Reconstruct signed display-gray differences after freezing vessel decisions.

Keep signed differences and the masks separate. Positive means darkening.
The local estimate only uses the original image around predicted vessels.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from xca_multiframe_repair import read_series, field
from v6_restore import windows

cv2.setNumThreads(1)


def refine(gray, signed, vessels, valid):
    # Smooth residual noise at the scale used for the V5 gray baseline.
    sm = cv2.GaussianBlur(signed.astype(np.float32),(0,0),.85)
    roi = cv2.dilate(vessels.astype('uint8'),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))) > 0
    # Exclude neighborhoods of blank boxes from local reconstruction.
    roi &= cv2.erode(valid.astype('uint8'),np.ones((11,11),np.uint8)) > 0
    if roi.any() and not roi.all():
        bg = cv2.inpaint(gray.astype(np.float32),roi.astype('uint8'),4,cv2.INPAINT_NS)
        sm[roi] = np.maximum(sm[roi], (bg-gray)[roi])
    return np.where(valid,np.clip(gray+sm,0,255)-gray,0)


def run(raw, background, manifest, masks, out):
    plan = list(windows(manifest))
    out.mkdir(parents=True,exist_ok=False)
    for seq, _, _, ids, first, name in plan:
        emit = ids[ids>=first]
        x = read_series(raw/seq)
        valid = field(x)
        with np.load(background/(seq+'.npz'),allow_pickle=False) as z:
            if (str(z['sequence']) != seq or not np.array_equal(z['valid'],valid)
                    or not np.array_equal(z['frame_ids'],np.arange(len(x)))):
                raise ValueError('misaligned background')
            residual = z['signed'][emit]
        with np.load(masks/name,allow_pickle=False) as z:
            v = z['after']
            if (str(z['sequence']) != seq or not np.array_equal(z['frame_ids'],emit)
                    or v.shape != residual.shape or v.dtype != bool
                    or not np.array_equal(z['valid'],valid) or (v & ~valid).any()):
                raise ValueError('misaligned predictions')
        y = np.stack([refine(x[i],residual[j],v[j],valid) for j,i in enumerate(emit)])
        if not np.isfinite(y).all():
            raise ValueError('non-finite reconstruction')
        np.savez(out/name,frame_ids=emit,sequence=seq,signed=y.astype('float16'))
        print(name,len(emit),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('raw','background','manifest','masks','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
