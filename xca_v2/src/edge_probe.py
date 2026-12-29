"""Recalculate the two outermost patch rows. No annotations are used.

Only rows 0:16 and 496:512 have no contributions from any other patch rows.
Outputs are for a paired padding ablation, not a new full-frame prediction.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import torch

from rpca_v2_runner import CKPT_PATH, build_hann2d
from xca_io import load_sequence


def boundary(job):
    repo, raw, seq, start, side, padding = job
    torch.set_num_threads(2)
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
    seq20 = load_sequence(seq, raw)['ori'][start:start+20]
    if seq20.shape != (20, 512, 512):
        raise ValueError('Invalid 20-frame window')
    raw = np.pad(seq20.astype(np.float32)/255., ((0,0),(16,16),(16,16)), mode=padding)
    patchrow = raw[:, :64] if side == 0 else raw[:, -64:]
    cvt = Converter()
    fmt = dict(pres='concat', shape=(64,64,20))
    a = np.zeros((64,544,20), np.float32)
    w = np.zeros((64,544,1), np.float32)
    win = build_hann2d()[..., None]
    with torch.no_grad():
        for col in range(0,512,32):
            p = patchrow[:,:,col:col+64].transpose(1,2,0).copy()
            L, S = net(torch.from_numpy(p))
            _, score = cvt.torch2np([L,S],[fmt,fmt])
            a[:,col:col+64] += score.astype(np.float32)*win
            w[:,col:col+64] += win
    sl = slice(16,32) if side == 0 else slice(32,48)
    vals = (a.astype(np.float16).astype(np.float32)/w)[sl,16:-16]
    return np.clip(vals.transpose(2,0,1)*255,0,255).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('repo','raw','out'):
        ap.add_argument(arg, type=Path)
    ap.add_argument('windows',nargs='+',help='SEQ@FIRST e.g. 545-16-1@40')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    t0 = time.monotonic()
    with ProcessPoolExecutor(2) as pool:
        for idx, item in enumerate(args.windows):
            seq, st = item.split('@')
            start = int(st)
            for pad in (('reflect','edge') if not idx else ('edge',)):
                jobs = [(args.repo,args.raw,seq,start,side,pad) for side in (0,1)]
                scores = np.concatenate(list(pool.map(boundary, jobs)), axis=1)
                np.savez_compressed(args.out/f'{seq}_{start}_{pad}.npz',
                                    scores=scores, frame_ids=np.arange(start,start+20))
                print(item,pad,round(time.monotonic()-t0,1),'seconds',flush=True)


if __name__ == '__main__':
    main()
