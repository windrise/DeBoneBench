"""Offline background evaluation. Call only on frozen outputs."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import average_precision_score
from xca_io import load_sequence

cv2.setNumThreads(1)


def audit(root, masks, folder):
    all_rows = []
    for path in sorted(folder.glob('*.npz')):
        seq = path.stem
        d = load_sequence(seq,root,with_reference=True)
        valid = cv2.imread(str(masks/(seq+'_valid_fov.png')),0)>0
        with np.load(path,allow_pickle=False) as z:
            r = z['signed'].astype(np.float32)
            if str(z['sequence']) != seq or not np.array_equal(z['frame_ids'],d['frame_ids']):
                raise ValueError('sequence mismatch')
        x = d['ori'].astype(np.float32)
        med = np.median(x,axis=0)
        results = []
        for j in range(len(x)):
            g = d['gt_ves'][j]>0
            truth = d['gt_bg'][j].astype(np.float32)-x[j]
            bg = valid & ~g
            vessel = valid & g
            row = []
            for residual in [med-x[j],r[j]]:
                ap = (average_precision_score(g[valid],np.maximum(residual[valid],0))
                      if vessel.any() else np.nan)
                outside = np.abs(residual[bg]).mean()
                inside = np.abs((truth-residual)[vessel]).mean() if vessel.any() else np.nan
                row.extend([ap,outside,inside])
            results.append(row)
        print(seq,len(results),np.round(np.nanmean(results,axis=0),5))
        all_rows.extend(results)
    if not all_rows:
        raise ValueError('no background estimates')
    print('mean AP / outside MAE / inside proxy MAE, median then rank model')
    print('TOTAL',len(all_rows),np.round(np.nanmean(all_rows,axis=0),5))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','masks','folder'):
        p.add_argument(name,type=Path)
    audit(**vars(p.parse_args()))
