"""Score frozen signed gray results. Uses reference images for evaluation only."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from eval_identity import image,check
from v6_restore import windows
from xca_io import load_sequence
from xca_multiframe_repair import multiframe,field


def compare(root, masks, manifest, background, out, temporal=None):
    cache = {}
    all_rows = []
    for seq, _, _, ids, first, name in windows(manifest):
        d = load_sequence(seq,root,with_reference=True)
        raw = d['ori']
        if seq not in cache:
            if temporal is None:
                cache[seq] = multiframe(raw,field(raw))[0].astype('float16')
            else:
                with np.load(temporal/(seq+'.npz'),allow_pickle=False) as z:
                    cache[seq] = z['signed_residual']
        emit = ids[ids>=first]
        check(cache[seq].shape == raw.shape,'bad V5 cache')
        old = cache[seq][emit].astype(np.float32)
        valid = image(masks/(seq+'_valid_fov.png'))
        with np.load(background/(seq+'.npz'),allow_pickle=False) as z:
            rank = z['signed'][emit].astype(np.float32)
        with np.load(out/name,allow_pickle=False) as z:
            check(np.array_equal(z['frame_ids'],emit) and str(z['sequence']) == seq,
                  'misaligned frames')
            final = z['signed'].astype(np.float32)
        rows = []
        for j,i in enumerate(emit):
            gt = d['gt_ves'][i]>0
            inside, outside = valid & gt, valid & ~gt
            truth = d['gt_bg'][i].astype(np.float32)-raw[i]
            row = []
            for r in (old[j],rank[j],final[j]):
                outside_mae = np.abs(r[outside]).mean()
                inside_mae = np.nan
                ap = np.nan
                if inside.any():
                    inside_mae = np.abs((truth-r)[inside]).mean()
                    ap = average_precision_score(gt[valid],np.maximum(r[valid],0))
                row.extend((ap,outside_mae,inside_mae))
            rows.append(row)
        print(name,len(rows),np.round(np.nanmean(rows,axis=0),5),flush=True)
        all_rows.extend(rows)
    print('V5 signed | rank | V6 signed (AP, outside MAE, inside proxy MAE)')
    print('TOTAL',len(all_rows),np.round(np.nanmean(all_rows,axis=0),5))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','masks','manifest','background','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--temporal',type=Path)
    compare(**vars(p.parse_args()))
