"""V5. Check questionable fork creation and distal support on frozen V4 links.

This is an offline, subtractive filter of proposed gap pixels. Its inputs are
the same unmodified 512-pixel score windows and the V4 decisions. It never
edits the original segmentation. All coordinates are in (row, column) order.
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from fork_identity import Window, forks, key, unit
from track_gaps import anchor_path


def sample(array, points):
    coords = np.rint(points).astype(int)
    if (coords < 0).any() or (coords >= array.shape).any():
        return None
    return array[tuple(coords.T)]


def matched_node(arms, projected, observed):
    """Require an unambiguous local correspondence of all three fork arms."""
    for node, target in observed:
        if np.linalg.norm(node - projected) > 4:
            continue
        for order in itertools.permutations(range(3)):
            if np.min(np.sum(arms * target[list(order)], axis=1)) >= .75:
                return True
    return False


def creates_unverified_fork(win, j, t, link, a, b):
    # A sharp bend is acceptable when the matching fork is visible.
    cosine = float(unit(a[-1]-a[0]) @ unit(b[0]-b[-1]))
    if cosine >= .5:
        return None
    before = win.mask[j]
    with_link = before.copy()
    gap = np.asarray(link['pixels'])
    with_link[tuple(gap.T)] = True
    tips = np.array([link['start'], link['end']])
    center = gap.mean(axis=0)
    existing = forks(before, tips, center)
    proposed = forks(with_link, tips, center)
    mapped = win.move(np.vstack([tips, center]), j, t)
    neighbors = forks(win.mask[t], mapped[:2], mapped[2])
    for node, arms in proposed:
        if np.linalg.norm(node-center) > 6:
            continue
        if any(np.linalg.norm(old-node) <= 3 for old, _ in existing):
            continue
        projected = win.move(node[None], j, t)[0]
        if not matched_node(arms, projected, neighbors):
            return dict(reason='unsupported_new_fork', node=node.tolist(),
                        projected_node=projected.round(2).tolist(), cosine=round(cosine, 3),
                        observed_forks=len(neighbors), offset=t-j)
    return None


def distal_conflict(win, j, t, arms):
    # Only check two-frame jumps. Require a simultaneous disappearance in
    # the intermediate frame and excessive drift on the very same arm.
    mid = (t+j)//2
    centerline = skeletonize(win.mask[t])
    if not centerline.any():
        return None
    distance = cv2.distanceTransform((~centerline).astype('uint8'), cv2.DIST_L2, 5)
    radii = cv2.distanceTransform(win.mask[j].astype('uint8'), cv2.DIST_L2, 5)
    for side, points in enumerate(arms):
        if len(points) < 7:
            continue
        through = sample(win.mask[mid], win.move(points, j, mid))
        delta = sample(distance, win.move(points[-3:], j, t))
        if through is None or delta is None:
            continue
        radius = float(np.median(sample(radii, points[-3:])))
        err = float(np.median(delta))
        coverage = float(through.mean())
        if coverage < .5 and err > max(2., radius):
            return dict(reason='distal_drift', side=side, offset=t-j,
                        coverage=round(coverage, 3), distance=round(err, 3),
                        radius=round(radius, 3))
    return None


def decide(win, j, link):
    # V4 already matched a fork, or multiple independent supporting frames
    # exist. Do not retract a link on the basis of a single weak projection.
    offsets = link['offsets']
    if link['reason'] == 'same_fork_arm' or len(offsets) != 1:
        return dict(retain=True, evidence='unchanged')
    t = j + offsets[0]
    if not 0 <= t < len(win.mask) or abs(t-j) not in (1, 2):
        raise ValueError('invalid supporting frame')
    sk = skeletonize(win.mask[j])
    p, q = link['start'], link['end']
    a, b = anchor_path(sk, p, q, 10), anchor_path(sk, q, p, 10)
    if min(len(a), len(b)) < 3:
        return dict(retain=True, evidence='short_anchor')
    conflict = creates_unverified_fork(win, j, t, link, a, b)
    if conflict is None and abs(t-j) == 2 and not link['short_offsets']:
        conflict = distal_conflict(win, j, t, (a, b))
    if conflict:
        return dict(retain=False, evidence=conflict.pop('reason'), diagnostic=conflict)
    return dict(retain=True, evidence='no_conflict')


def run(chunk: Path, pool: Path, previous: Path, out: Path):
    with np.load(chunk, allow_pickle=False) as data:
        ids = data['frame_ids']
        prob = np.clip(data['vessel_cont'].astype(np.float32)/55, 0, 2)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or ids.min() < 0
            or prob.shape != (len(ids), 512, 512) or not np.isfinite(prob).all()
            or not np.all(np.diff(ids.astype(int)) == 1)):
        raise ValueError('invalid window')
    with np.load(pool/'temporal.npz', allow_pickle=False) as data:
        prob *= data['valid']
    win = Window(prob)
    with np.load(previous/'rpca_identity.npz', allow_pickle=False) as data:
        if not (np.array_equal(ids, data['frame_ids']) and np.array_equal(win.mask, data['before'])):
            raise ValueError('mismatched V4 inputs')
        old = data['added']
        if (old & win.mask).any() or not np.array_equal(data['after'], old | win.mask):
            raise ValueError('invalid V4 masks')
    orig = json.loads((previous/'rpca_identity_paths.json').read_text())
    if set(orig) != set(map(str, ids)):
        raise ValueError('path frame mismatch')
    added = np.zeros_like(win.mask)
    paths, audit = {}, {}
    for j, i in enumerate(ids):
        name = str(i)
        paths[name], audit[name] = [], []
        check = np.zeros_like(old[j])
        if len({key(r) for r in orig[name]}) != len(orig[name]):
            raise ValueError('duplicate V4 link')
        for row in orig[name]:
            points = np.array(row['pixels'])
            if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in 'iu'
                    or not points.size or points.min() < 0 or points.max() >= 512):
                raise ValueError('invalid pixels')
            idx = tuple(points.T)
            if check[idx].any() or not old[j][idx].all():
                raise ValueError('overlapping or unknown path')
            check[idx] = True
            record = dict(row, **decide(win, j, row))
            audit[name].append(record)
            if record['retain']:
                added[j][idx] = True
                paths[name].append(record)
        if not np.array_equal(check, old[j]):
            raise ValueError('V4 path and mask differ')
        win.flows.clear()
    if (added & ~old).any():
        raise ValueError('unexpected path')
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'rpca_consensus.npz', frame_ids=ids, before=win.mask,
                        added=added, after=win.mask | added)
    (out/'rpca_consensus_paths.json').write_text(json.dumps(paths, indent=1))
    (out/'consensus_audit.json').write_text(json.dumps(audit, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('chunk', 'pool', 'previous', 'out'):
        parser.add_argument(field, type=Path)
    run(**vars(parser.parse_args()))
