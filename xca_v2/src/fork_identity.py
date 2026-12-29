"""Offline fork identity check on a frozen V3 shortlist, without labels.

A verified fork has exactly three persistent arms in a local annulus. Do not
interpret the resulting 2D continuity hypotheses as an anatomical tree.
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

cv2.setNumThreads(1)


def unit(v):
    return v / max(1e-6, np.linalg.norm(v))


def directions(sk, node):
    """Remove the central junction. Count arms reaching beyond a short spur."""
    y, x = node
    if min(y, x, sk.shape[0]-y-1, sk.shape[1]-x-1) < 11:
        return None
    patch = sk[y-11:y+12, x-11:x+12]
    yy, xx = np.mgrid[-11:12, -11:12]
    radius = np.hypot(yy, xx)
    # A nearby, disconnected vessel is not an arm of this junction.
    _, pieces = cv2.connectedComponents((patch & (radius <= 11)).astype('uint8'),
                                        connectivity=8)
    if pieces[11, 11] == 0:
        return None
    ring = (pieces == pieces[11, 11]) & (radius > 2.5)
    n, labels = cv2.connectedComponents(ring.astype(np.uint8), connectivity=8)
    vectors = []
    for c in range(1, n):
        coords = np.argwhere(labels == c)-11
        lengths = np.linalg.norm(coords, axis=1)
        if lengths.min() < 4 and lengths.max() >= 6:
            far = coords[lengths >= lengths.max()-1.5]
            vectors.append(unit(far.mean(axis=0)))
    if len(vectors) != 3:
        return None
    return np.asarray(vectors)


def forks(mask, tips, gap):
    """Return true three-arm junctions near this candidate, on its local tree."""
    pad = 34
    center = np.rint(gap).astype(int)
    lo, hi = np.maximum(center-pad, 0), np.minimum(center+pad+1, mask.shape)
    patch = mask[lo[0]:hi[0], lo[1]:hi[1]]
    sk = skeletonize(patch)
    degree = cv2.filter2D(sk.astype('uint8'), -1, np.ones((3, 3), np.uint8),
                          borderType=cv2.BORDER_CONSTANT)
    _, components = cv2.connectedComponents(patch.astype('uint8'), connectivity=8)
    near_tips = set()
    for tip in tips:
        y, x = np.rint(tip-lo).astype(int)
        if 0 <= y < len(patch) and 0 <= x < patch.shape[1]:
            near_tips.update(np.unique(components[max(0,y-2):y+3, max(0,x-2):x+3]))
    candidates = np.argwhere(sk & (degree >= 4))
    result = []
    for p in sorted(candidates, key=lambda q: np.linalg.norm(q+lo-gap)):
        v = p+lo
        if np.linalg.norm(v-gap) > 18 or components[tuple(p)] not in near_tips:
            continue
        if any(np.linalg.norm(v-other[0]) <= 3 for other in result):
            continue
        arms = directions(sk, p)
        if arms is not None:
            result.append((v, arms))
    return result


def identity(one, two, projected, gap1, gap2):
    """Match all arms bijectively and require the same arm facing the gap."""
    p, a = one
    q, b = two
    err = float(np.linalg.norm(projected-q))
    if err > 4:
        return None
    da, db = a @ unit(gap1-p), b @ unit(gap2-q)
    ia, ib = int(da.argmax()), int(db.argmax())
    if min(da[ia], db[ib]) < .75:
        return None
    if min(np.sort(da)[-1]-np.sort(da)[-2], np.sort(db)[-1]-np.sort(db)[-2]) < .10:
        return None
    best = None
    for perm in itertools.permutations(range(3)):
        if perm[ia] != ib:
            continue
        cosine = float(np.min(np.sum(a*b[list(perm)], axis=1)))
        if cosine >= .75 and (best is None or cosine > best['min_cos']):
            best = dict(nodes=[p.tolist(), q.tolist()], match=list(perm),
                        arm=ia, distance=round(err, 3), min_cos=round(cosine, 3),
                        directions=[a.round(3).tolist(), b.round(3).tolist()])
    return best


class Window:
    def __init__(self, prob):
        self.mask = prob > 1
        self.images = np.rint(255*np.clip(prob, 0, 1)).astype('uint8')
        self.flows = {}

    def move(self, points, s, t):
        if s == t:
            return points.copy()
        if (s, t) not in self.flows:
            self.flows[s, t] = cv2.calcOpticalFlowFarneback(
                self.images[s], self.images[t], None, .5, 3, 19, 3, 5, 1.2, 0)
        flow = self.flows[s, t]
        y, x = points.T.astype(np.float32)
        delta = cv2.remap(flow, x[:, None], y[:, None], cv2.INTER_LINEAR)
        return points + delta[:, 0, ::-1]

    def decide(self, j, link):
        prior = bool(link['accepted'] or link['recovered'])
        off, short = link['offsets'], link['short_offsets']
        rescue = not prior and link['motion'] >= 1 and bool(set(off) & set(short))
        distant = prior and len(off) == 1 and abs(off[0]) == 2 and not short
        record = dict(keep=prior, reason='unchanged')
        if not (rescue or distant):
            return record
        tips = np.array([link['start'], link['end']])
        gap = np.asarray(link['pixels']).mean(0)
        points = np.vstack((tips, gap))
        t = j + (off[0] if distant else min(set(off) & set(short)))
        mid = j + int(np.sign(t-j))
        if min(mid, t) < 0 or max(mid, t) >= len(self.mask):
            raise ValueError('support outside time window')
        def positions(u):
            pts = self.move(points, j, u)
            return pts[2], forks(self.mask[u], pts[:2], pts[2])

        here, source = positions(j)
        there, dest = positions(t)
        def match(nodes1, nodes2, s, u, g1, g2):
            for node in nodes1:
                mapped = self.move(node[0][None], s, u)
                for other in nodes2:
                    found = identity(node, other, mapped[0], g1, g2)
                    if found:
                        return found
            return None

        record.update(source_nodes=[n[0].tolist() for n in source],
                      support_nodes=[n[0].tolist() for n in dest], offset=t-j)
        if rescue:
            # Never invent a fork inside the gap. Both tips must extend the
            # same pre-existing arm, away from the node, in the observed image.
            for node in source:
                vectors = tips-node[0]
                radial = np.linalg.norm(vectors, axis=1)
                if radial.min() < 4 or unit(vectors[0]) @ unit(vectors[1]) < .8:
                    continue
                proof = match([node], dest, j, t, here, there)
                if proof:
                    return dict(record, keep=True, reason='same_fork_arm', proof=proof)
            return record
        # A two-frame jump alone is ambiguous. Require positive evidence of
        # a persistent competing fork in BOTH intervening and supporting frames.
        middle, via = positions(mid)
        record.update(middle_nodes=[n[0].tolist() for n in via])
        for node in via:
            proof = match([node], dest, mid, t, middle, there)
            if not proof:
                continue
            if match(source, [node], j, mid, here, middle):
                continue
            return dict(record, keep=False, reason='unmatched_fork', proof=proof)
        return record


def key(row):
    return tuple(sorted((tuple(row['start']), tuple(row['end'])))), tuple(sorted(map(tuple, row['pixels'])))


def run(chunk: Path, pool: Path, previous: Path, out: Path):
    with np.load(chunk, allow_pickle=False) as data:
        ids = data['frame_ids']
        prob = np.clip(data['vessel_cont'].astype(np.float32)/55, 0, 2)
    with np.load(pool/'temporal.npz', allow_pickle=False) as data:
        prob *= data['valid']
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or ids.min() < 0
            or prob.shape != (len(ids), 512, 512) or not np.isfinite(prob).all()
            or not np.all(np.diff(ids.astype(int)) == 1)):
        raise ValueError('invalid score window')
    window = Window(prob)
    for folder, name in [(pool, 'rpca'), (previous, 'rpca_combined')]:
        with np.load(folder/(name+'.npz'), allow_pickle=False) as data:
            if not np.array_equal(ids, data['frame_ids']) or not np.array_equal(window.mask, data['before']):
                raise ValueError('different window or segmentation')
            if name == 'rpca':
                candidates = data['added']
            else:
                v3 = data['added']
    def read(directory, file):
        return json.loads((directory/file).read_text())
    audit = read(previous, 'tracking_audit.json')
    candidate_rows = read(pool, 'rpca_paths.json')
    prior = read(previous, 'rpca_combined_paths.json')
    added = np.zeros_like(window.mask)
    def mask_of(links):
        mask = np.zeros(window.mask.shape[1:], dtype=bool)
        for link in links:
            pts = np.asarray(link['pixels'])
            if (pts.ndim != 2 or pts.shape[1] != 2 or pts.dtype.kind not in 'iu'
                    or not pts.size or pts.min() < 0 or pts.max() >= 512):
                raise ValueError('bad gap pixels')
            mask[tuple(pts.T)] = True
        return mask

    paths, details = {}, {}
    for j, i in enumerate(ids):
        name = str(i)
        rows = audit[name]
        if (len({key(r) for r in rows}) != len(rows)
                or not np.array_equal(mask_of(rows), candidates[j])
                or not np.array_equal(mask_of(prior[name]), v3[j])):
            raise ValueError('path masks differ from input')
        if ({key(r) for r in rows} != {key(r) for r in candidate_rows[name]} or
                {key(r) for r in rows if r['accepted'] or r['recovered']} !=
                {key(r) for r in prior[name]}):
            raise ValueError('inconsistent V3 records')
        paths[name], details[name] = [], []
        for q in rows:
            vote = window.decide(j, q)
            details[name].append(dict(q, **vote))
            if vote['keep']:
                paths[name].append(dict(q, **vote))
                added[j][tuple(np.array(q['pixels']).T)] = True
        window.flows.clear()
    if (added & ~candidates).any() or (added & window.mask).any():
        raise ValueError('new or overlapping pixels')
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'rpca_identity.npz', frame_ids=ids, before=window.mask,
                        added=added, after=window.mask | added)
    (out/'rpca_identity_paths.json').write_text(json.dumps(paths, indent=1))
    (out/'identity_decisions.json').write_text(json.dumps(details, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('chunk', 'pool', 'previous', 'out'):
        parser.add_argument(field, type=Path)
    run(**vars(parser.parse_args()))
