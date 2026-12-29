"""Training-free XCA refinement using fixed V5 decisions and original frames.

Window manifest is a JSON array of {seq, chunk, prior, first}. first is the
first zero-based frame to emit. chunk is the frozen V2 NPZ file, prior the V5
prediction directory. Do not concatenate overlapping BN windows.
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from xca_multiframe_repair import read_series, field, neighbor_support

cv2.setNumThreads(1)


def windows(manifest):
    seen = set()
    items = json.loads(manifest.read_text())
    if not items:
        raise ValueError('empty manifest')
    for item in items:
        seq = item['seq']
        if not seq or Path(seq).name != seq or seq in ('.','..'):
            raise ValueError('bad sequence ID')
        chunk = Path(item['chunk'])
        with np.load(chunk, allow_pickle=False) as z:
            ids = z['frame_ids']
        if (ids.shape != (20,) or ids.dtype.kind not in 'iu' or ids[0] < 0 or
                not np.all(np.diff(ids.astype(int)) == 1)):
            raise ValueError('expected a 20-frame window')
        first = item.get('first', int(ids[0]))
        if not isinstance(first, int) or first not in ids:
            raise ValueError('bad start')
        emit = [(seq, int(i)) for i in ids if i >= first]
        if seen.intersection(emit):
            raise ValueError('duplicate emitted frame')
        seen.update(emit)
        yield seq, chunk, Path(item['prior']), ids, first, f'{seq}_f{ids[0]:02d}.npz'


def rim(median, before, gray=None, protect=None):
    """Long bands at a dark stationary boundary. Keep any inward continuation."""
    bad = np.zeros_like(before)
    for k in range(4):
        m = np.rot90(median, k)
        b = np.rot90(before, k, (1,2))
        out = np.rot90(bad, k, (1,2))
        dark = m[8:16].mean(0) - m[:3].mean(0)
        span = cv2.blur((dark > 5).astype(np.float32)[None], (49,1))[0]
        occupied = b[:,:6].any(axis=1).mean(axis=0)
        freq = cv2.blur(occupied[None], (49,1))[0]
        band = (freq > .32) & ((span > .45) | (freq > .78))
        for j, mask in enumerate(b):
            roots = np.any(mask[7:13], axis=0)
            keep = cv2.dilate(roots.astype(np.uint8)[None], np.ones((1,15),np.uint8))[0]
            candidate = mask[:7] & band & (keep == 0)
            if gray is not None and candidate.any():
                # Do not trim the side in frames with substantial darkening.
                delta = m[:7] - np.rot90(gray[j],k)[:7]
                if (delta[candidate] > 6).mean() > .20:
                    continue
                if protect is None or not protect[j]:
                    out[j,:7] |= candidate
                    continue
                # Retain darker segments along the rim, even for slow motion.
                profile = np.rot90(gray[j], k)[:3].mean(0).astype(np.float32)
                profile = cv2.blur(profile[None],(7,1))[0]
                typical = np.median(profile[candidate.any(0)])
                candidate &= profile[None] >= typical - 8
            out[j,:7] |= candidate
    return bad


def tubes(gray):
    """Two-sided dark ridge response averaged along its tangent."""
    a = cv2.GaussianBlur(gray.astype(np.float32), (5,5), .95)
    p = np.pad(a, 7, mode='edge')
    response = np.zeros_like(a)
    for radius in (3,6):
        for t in np.arange(8)*np.pi/8:
            y, x = np.rint([np.sin(t)*radius, np.cos(t)*radius]).astype(int)
            ridge = np.minimum(p[7+y:519+y,7+x:519+x], p[7-y:519-y,7-x:519-x])-a
            dy, dx = np.rint([np.cos(t)*2, -np.sin(t)*2]).astype(int)
            kernel = np.zeros((5,5),np.float32)
            cv2.line(kernel, (2+dx,2+dy), (2-dx,2-dy), 1.)
            line = cv2.filter2D(ridge,-1,kernel/kernel.sum(),borderType=cv2.BORDER_REPLICATE)
            np.maximum(response, np.minimum(ridge,line), out=response)
    return response


def anchored(base, weak):
    """A growth component must extend beyond the contour and touch just one tree."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8))
    if n == 1 or not base.any():
        return np.zeros_like(base)
    old_n, old = cv2.connectedComponents(base.astype(np.uint8))
    ker = np.ones((3,3),np.uint8)
    low = cv2.erode(np.where(old,old,old_n).astype(np.float32), ker)
    high = cv2.dilate(old.astype(np.float32), ker)
    lo = np.full(n,old_n)
    hi = np.zeros(n)
    far = np.zeros(n)
    ids = lab[weak]
    np.minimum.at(lo, ids, low[weak])
    np.maximum.at(hi, ids, high[weak])
    dist = cv2.distanceTransform((~base).astype(np.uint8),cv2.DIST_L2,5)
    np.maximum.at(far, ids, dist[weak])
    keep = (lo == hi) & (hi > 0) & (far >= 3) & (stats[:,4] >= 8)
    keep[0] = False
    return keep[lab]


def avoid_splits(mask, drop):
    # Roll back removals for any component that would be left in pieces.
    n, old = cv2.connectedComponents(mask.astype('uint8'))
    count, new = cv2.connectedComponents((mask & ~drop).astype('uint8'))
    mapping = np.zeros(count, np.int32)
    mapping[new] = old
    sizes = np.bincount(mapping[1:], minlength=n)
    return drop & (sizes[old] <= 1)


def recover(gray, residual, valid, score, support, base, prior):
    ridge = tubes(gray)
    weak = ((score > 12) & (residual > 3) & (ridge > 3) & (support > 12))
    weak |= ((score > 6) & (residual > 6) & (ridge > 5) & (support > 8))
    _, labels, props, _ = cv2.connectedComponentsWithStats(base.astype('uint8'))
    large = base & (props[:,4] >= 100)[labels]
    layer = anchored(base, weak & valid & ~prior)
    nt, groups = cv2.connectedComponents(layer.astype('uint8'))
    neighbor = cv2.dilate(large.astype(np.uint8),np.ones((3,3),np.uint8)) > 0
    rooted = np.zeros(nt,bool)
    rooted[groups[neighbor]] = True
    rooted[0] = False
    return rooted[groups]


def run(raw, background, manifest, out):
    plan = list(windows(manifest))
    out.mkdir(parents=True, exist_ok=False)
    for seq, chunk, prior, ids, first, name in plan:
        x = read_series(raw/seq)
        valid = field(x)
        with np.load(background/(seq+'.npz'), allow_pickle=False) as z:
            if (str(z['sequence']) != seq or not np.array_equal(z['valid'],valid)
                    or not np.array_equal(z['frame_ids'],np.arange(len(x)))
                    or ids[-1] >= len(x)):
                raise ValueError('background mismatch')
            res = z['signed'][ids].astype(np.float32)
        with np.load(chunk, allow_pickle=False) as z:
            scores = z['vessel_cont'].astype(np.float32)
        with np.load(prior/'rpca_consensus.npz', allow_pickle=False) as z:
            before, add, v5 = (z[k] for k in ('before','added','after'))
            if (not np.array_equal(z['frame_ids'],ids) or
                    not all(m.shape == (len(ids),512,512) and m.dtype == bool for m in (before,add,v5))
                    or scores.shape != before.shape or res.shape != scores.shape
                    or not np.isfinite(scores).all() or not np.isfinite(res).all()
                    or not np.array_equal(before, (scores > 55) & valid)
                    or (before & add).any() or (add & ~valid).any()
                    or not np.array_equal(v5, before | add)):
                raise ValueError('inconsistent V2/V5 inputs')
        median = np.median(x,axis=0)
        cut = rim(median,before,x[ids])
        # If more than a fifth of a frame could disappear, protect dark
        # segments even at the cost of leaving part of a border artifact.
        risk = cut.sum((1,2)) > .2*before.sum((1,2))
        if risk.any():
            cut = rim(median,before,x[ids],risk)
        # A large subthreshold population makes the weak-score test ambiguous.
        diffuse = ((scores > 15) & ~before & valid).sum() > .05*len(ids)*valid.sum()
        prob = np.clip(scores/55.,0,2)*valid
        grown = []
        take = ids >= first
        for j in np.flatnonzero(take):
            guard = cv2.dilate(add[j].astype(np.uint8),np.ones((7,7),np.uint8))
            cut[j] = avoid_splits(v5[j], cut[j] & (guard == 0))
            if diffuse:
                grown.append(np.zeros_like(before[j]))
                continue
            base = v5[j] & ~cut[j]
            support = neighbor_support(prob,j)*55.
            grown.append(recover(x[ids[j]],res[j],valid,scores[j],support,base,v5[j]))
        grown = np.stack(grown)
        final = (v5[take] & ~cut[take]) | grown
        np.savez_compressed(out/name, frame_ids=ids[take], sequence=seq, after=final,
                            removed=cut[take], grown=grown, valid=valid)
        print(name,int(take.sum()),int(cut[take].sum()),int(grown.sum()),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('raw','background','manifest','out'):
        ap.add_argument(key,type=Path)
    run(**vars(ap.parse_args()))
