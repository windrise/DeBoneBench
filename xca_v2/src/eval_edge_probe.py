"""Offline evaluation of the first and last 16 rows, without overlap repeats."""
import argparse
from pathlib import Path

import numpy as np
from v6_restore import windows
from eval_identity import check, image


def evaluate(data, masks, manifest, padding):
    total = np.zeros(4,dtype=int)
    count = 0
    for seq, chunk, prior, ids, first, name in windows(manifest):
        cols = np.r_[:16,496:512]
        with np.load(chunk,allow_pickle=False) as z:
            initial = z['vessel_cont'][:,cols]
        path = padding/f'{seq}_{ids[0]}_reflect.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                check(np.array_equal(z['scores'],initial),'reflect control changed')
                print('identical reflect control',name)
        with np.load(padding/f'{seq}_{ids[0]}_edge.npz',allow_pickle=False) as z:
            check(np.array_equal(z['frame_ids'],ids),'window changed')
            new = z['scores']
        region = image(masks/(seq+'_valid_fov.png'))[cols]
        take = ids>=first
        gt = np.array([image(data/seq/f'vessel_{i+1}.png')[cols] for i in ids[take]])
        check(new.shape == initial.shape and np.isfinite(new).all(),'invalid probe')
        pred = [initial[take]>55,new[take]>55]
        counts = np.array([(region & m & ref).sum() for m in pred for ref in (gt,~gt)])
        print(name,int(take.sum()),counts)
        total += counts
        count += int(take.sum())
    print('frames, reflect TP/FP, edge TP/FP',count,total)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data','masks','manifest','padding'):
        p.add_argument(key,type=Path)
    evaluate(**vars(p.parse_args()))
