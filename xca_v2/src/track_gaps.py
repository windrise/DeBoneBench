"""Additional offline tracking for 512 x 512 XCA. Uses only predictions and
original intensities. All accepted links remain separate, reversible proposals.
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from skimage.morphology import skeletonize

from xca_multiframe_repair import corroborate, read_series


def anchor_path(sk, start, other, depth=5):
    """Walk back into a segment. Prefer the tangent away from the gap at forks."""
    start = np.asarray(start, dtype=int)
    axis = start - np.asarray(other)
    axis = axis / max(1., np.linalg.norm(axis))
    paths = [[tuple(start)]]
    seen = {tuple(start)}
    for _ in range(depth):
        grown = []
        for chain in paths:
            y, x = chain[-1]
            y0, x0 = max(0, y-1), max(0, x-1)
            for q in np.argwhere(sk[y0:y+2, x0:x+2]) + [y0, x0]:
                if tuple(q) not in seen:
                    grown.append(chain + [tuple(q)])
                    seen.add(tuple(q))
        if not grown:
            break
        paths = grown
    return np.array(max(paths, key=lambda p: (np.array(p[-1]) - start) @ axis))


def stroke(link, sk):
    """Ordered anchors, observed ends, gap and opposing anchor."""
    a, b = link['start'], link['end']
    left = anchor_path(sk, a, b)
    right = anchor_path(sk, b, a)
    if min(len(left), len(right)) < 3:
        return None
    return np.vstack((left[::-1], np.asarray(link['pixels']), right))


def on_track(track, flow, back, observed):
    """Check round trip, anchor separation and a single local component."""
    idx = tuple(track.T)
    disp = flow[idx][:, ::-1]
    new = track + disp
    if new.min() < 3 or new.max() > min(observed.shape)-4:
        return False
    inv = cv2.remap(back, new[:, 1:2].astype('f'), new[:, :1].astype('f'),
                    cv2.INTER_LINEAR)[:, 0, ::-1]
    if np.max(np.linalg.norm(inv+disp, axis=1)) > 1.5:
        return False
    if np.max(np.linalg.norm(disp, axis=1)) > 30:
        return False
    length = np.linalg.norm(track[0]-track[-1])
    if length < 3 or not .65*length <= np.linalg.norm(new[0]-new[-1]) <= 1.5*length:
        return False
    q = np.rint(new).astype(int)
    lo, hi = q.min(0)-3, q.max(0)+4
    sub = observed[lo[0]:hi[0], lo[1]:hi[1]]
    ij = tuple((q-lo).T)
    mask = np.zeros_like(sub, np.uint8)
    cv2.polylines(mask, [(q-lo)[:, ::-1].astype('int32')], False, 1, 1)
    band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels = cv2.connectedComponents((band & sub).astype('uint8'), connectivity=8)
    for c in range(1, n):
        near = cv2.dilate((labels == c).astype('uint8'), np.ones((3, 3), np.uint8))
        if near[ij].all() and np.mean(labels[ij] == c) >= .5:
            return True
    return False


def cross_profile(image, link):
    """Median dark-line contrast on both flanks of the proposed gap."""
    p = np.array(link['pixels'])
    d = np.subtract(link['end'], link['start'])
    normal = np.array([-d[1], d[0]]) / max(1., np.linalg.norm(d))
    def value(offset):
        q = np.rint(p+normal*offset).astype(int)
        return image[tuple(q.T)]
    center = value(0)
    return max(float(np.median(np.minimum(value(r), value(-r))-center))
               for r in (3, 5, 8))


def recover_supported(link, short, contrast):
    """Allow a short confirmed gap when the more distant anchors are unreliable.

    Require independent local contrast and mean motion-warped signal above
    the original segmentation cutoff. This rule is exploratory.
    """
    return bool(short and contrast >= 3 and link['motion'] >= 1.0)


def track_frame(candidates, prob, j, raw):
    if not candidates:
        return []
    sk = skeletonize(prob[j] > 1)
    tracks = [stroke(link, sk) for link in candidates]
    support = [[] for _ in tracks]
    img = cv2.GaussianBlur(raw.astype('float32'), (0, 0), .9)
    def strength(t):
        return np.rint(np.clip(prob[t], 0, 1)*255).astype(np.uint8)
    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 19, 3, 5, 1.2, 0)
    a = strength(j)
    for t in range(max(0, j-2), min(len(prob), j+3)):
        if t == j:
            continue
        b = strength(t)
        fw, bw = flow(a, b), flow(b, a)
        obs = prob[t] > 1
        for n, tr in enumerate(tracks):
            if tr is not None and on_track(tr, fw, bw, obs):
                support[n].append(t-j)
    _, local = corroborate(prob[j] > 1, candidates, prob, j)
    rows = []
    for link, offsets in zip(candidates, support):
        contrast = cross_profile(img, link)
        accept = len(offsets) >= 2 or (len(offsets) == 1 and contrast >= 3)
        short = next((r['confirmed_in_offsets'] for r in local
                      if r['pixels'] == link['pixels']), [])
        recover = not accept and recover_supported(link, short, contrast)
        rows.append(dict(link, offsets=offsets, short_offsets=short,
                         dark_contrast=round(contrast, 3),
                         accepted=bool(accept), recovered=recover))
    return rows


def run(raw_dir, chunk, repair_dir, out):
    raw = read_series(raw_dir)
    with np.load(chunk, allow_pickle=False) as z:
        ids = z['frame_ids']
        prob = np.clip(z['vessel_cont'].astype(np.float32)/55., 0, 2)
    with np.load(repair_dir/'temporal.npz', allow_pickle=False) as z:
        prob *= z['valid']
    with np.load(repair_dir/'rpca.npz', allow_pickle=False) as z:
        base = z['before']
        old = z['added']
        if (not np.array_equal(ids, z['frame_ids']) or not np.array_equal(base, prob > 1)
                or not np.all(np.diff(ids.astype(int)) == 1)
                or min(ids) < 0 or max(ids) >= len(raw)):
            raise ValueError('Scores do not match repair inputs')
    candidates = json.loads((repair_dir/'rpca_paths.json').read_text())
    results = {}
    for j, i in enumerate(ids):
        rows = track_frame(candidates[str(i)], prob, j, raw[i])
        results[str(i)] = rows
    out.mkdir(parents=True, exist_ok=True)
    for name, recover in [('rpca_tracked', False), ('rpca_combined', True)]:
        accepted = {}
        added = np.zeros_like(base)
        for j, i in enumerate(ids):
            keep = [q for q in results[str(i)]
                    if q['accepted'] or (recover and q['recovered'])]
            accepted[str(i)] = keep
            for q in keep:
                added[j][tuple(np.array(q['pixels']).T)] = True
        if (added & ~old).any() or (added & base).any():
            raise ValueError('Inconsistent candidate masks')
        np.savez_compressed(out/(name+'.npz'), frame_ids=ids, before=base,
                            added=added, after=base | added)
        (out/(name+'_paths.json')).write_text(json.dumps(accepted, indent=1))
        print(raw_dir.name, name, sum(map(len, accepted.values())), int(added.sum()))
    (out/'tracking_audit.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw_dir', 'chunk', 'repair_dir', 'out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
