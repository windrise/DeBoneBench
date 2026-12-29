"""Fixed diagnostic for 545 f50. Only frozen scores and raw frames select patches."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from rpca_v2_runner import CKPT_PATH
from xca_multiframe_repair import read_series, field


def floor_bn(m, inp, out):
    x = inp[0]
    var = x.var((0,2,3),unbiased=False,keepdim=True)
    scale = torch.sqrt((var+m.eps)/(var.clamp_min(1.e-4)+m.eps))
    bias = m.bias[None,:,None,None] if m.affine else 0
    return (out-bias)*scale+bias


def select(valid, early, late):
    with np.load(early,allow_pickle=False) as a, np.load(late,allow_pickle=False) as b:
        if (not np.array_equal(a['frame_ids'],np.arange(20,40)) or
                not np.array_equal(b['frame_ids'],np.arange(40,60))):
            raise ValueError('expected f20 and f40 windows')
        peak = a['vessel_cont'][:10].astype('f').mean(0)
        now = b['vessel_cont'][10].astype('f')
    rows = []
    for y in range(16,448,32):
        for x in range(16,448,32):
            z = np.s_[y:y+64,x:x+64]
            if valid[z].mean() < .99:
                continue
            rows.append((float((peak[z]-now[z]).mean()),float((peak[z]+now[z]).mean()),y,x))
    picks = []
    for k in range(4):
        delta, level, y, x = max(rows,key=lambda r:r[0] if k<3 else -r[1])
        picks.append((y,x))
        rows = [r for r in rows if abs(y-r[2])>=64 or abs(x-r[3])>=64]
    return picks


def run(repo, raw, early, late, out):
    torch.set_num_threads(1)
    sys.path.insert(0, str(repo))
    from network.RPCAUNet import RPCAUNet
    from classes.Dataset import Converter
    ck = torch.load(repo/'Results'/CKPT_PATH.name, map_location='cpu', weights_only=True)
    net = RPCAUNet(dict(layers=4, kernel=[(5, 1)]*2+[(3, 1)]*2,
                        coef_L=.4, coef_S=1.8, CalInGPU=False))
    net.load_state_dict(ck)
    net.requires_grad_(False)
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.track_running_stats = False
            m.running_mean = m.running_var = None
    images = read_series(raw)
    picks = select(field(images),early,late)
    cvt = Converter()
    fmt = dict(pres='concat',shape=(64,64,20))
    results = []
    for alternate in (False,True):
        frames = np.r_[20:30,45:55] if alternate else np.arange(40,60)
        pos = np.flatnonzero(frames == 50)[0]
        for floor in (False,True):
            hooks = [m.register_forward_hook(floor_bn) for m in net.modules()
                     if floor and isinstance(m, torch.nn.BatchNorm2d)]
            scores = []
            with torch.no_grad():
                for y,x in picks:
                    p = images[frames,y:y+64,x:x+64].astype('f')/255.
                    l,s = net(torch.from_numpy(p.transpose(1,2,0).copy()))
                    _,score = cvt.torch2np([l,s],[fmt,fmt])
                    scores.append(np.clip(score[:,:,pos]*255.,0,255))
            for h in hooks:
                h.remove()
            results.append(scores)
            print('mixed',alternate,'floor',floor,flush=True)
    with out.open('xb') as f:
        np.savez(f,scores=np.asarray(results),yx=picks)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo','raw','early','late','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
