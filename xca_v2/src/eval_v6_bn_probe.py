"""Offline paired diagnostic on the four frozen f50 patches. No fusion."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from eval_identity import image,check


def run(data,masks,path):
    gt = image(data/'545-16-1/vessel_51.png')
    valid = image(masks/'545-16-1_valid_fov.png')
    with np.load(path,allow_pickle=False) as z:
        boxes = z['yx']
        a = z['scores']
    check(a.shape == (4,4,64,64) and np.isfinite(a).all(),'bad patch outputs')
    print('f50 boxes yx',boxes.tolist())
    def patches(m):
        return np.array([m[y:y+64,x:x+64] for y,x in boxes])
    g,v = patches(gt),patches(valid)
    print('GT per box',(g&v).sum((1,2)))
    for tag, scores in zip(('control','floor','mixed','both'),a):
        y, s = g[:3][v[:3]], scores[:3][v[:3]]
        ap = average_precision_score(y,s) if y.any() else np.nan
        print(tag, 'AP',round(ap,5), 'TP',int((y & (s>55)).sum()),
              'FP',int((~y & (s>55)).sum()),'fourth max',round(float(scores[3][v[3]].max())/255,4))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data','masks','path'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
