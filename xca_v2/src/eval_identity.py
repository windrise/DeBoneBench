"""Read frozen outputs, then score V3/V4 link identities against 2D labels.

One row per original candidate. This module is never imported by inference.
Run from the repo root after eval_repair.py or with explicit paths.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

cv2.setNumThreads(1)


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def key(link):
    ends = tuple(sorted((tuple(link['start']), tuple(link['end']))))
    return ends, tuple(sorted(map(tuple, link['pixels'])))


def load(d, name):
    with np.load(d/(name + '.npz'), allow_pickle=False) as z:
        ids, before, add, result = (z[k] for k in ('frame_ids', 'before', 'added', 'after'))
    check(len(ids) == len(before) and np.all(np.diff(ids.astype(int)) == 1), 'misaligned frames')
    check(before.shape == add.shape == result.shape and
          all(m.dtype == bool for m in (before, add, result)), 'invalid masks')
    check(not np.any(before & add) and np.array_equal(result, before | add), 'altered input')
    records = json.loads((d/(name+'_paths.json')).read_text())
    check(set(records) == set(map(str, ids)), 'unexpected frame keys')
    lookup = {}
    for j, i in enumerate(ids):
        rows = records[str(i)]
        keys = {key(q) for q in rows}
        check(len(keys) == len(rows), 'duplicate link')
        mask = np.zeros_like(add[j])
        for ends, pixels in keys:
            pts = np.asarray(pixels)
            check(pts.size and np.all(pts >= 0) and np.all(pts < mask.shape), 'bad coordinates')
            check(not mask[tuple(pts.T)].any() and len(set(pixels)) == len(pixels), 'overlap')
            mask[tuple(pts.T)] = True
        check(np.array_equal(mask, add[j]), 'path JSON disagrees with added mask')
        lookup[int(i)] = keys
    return ids, before, result, lookup


def cc(mask):
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]


def image(path):
    im = cv2.imread(str(path), 0)
    if im is None:
        raise FileNotFoundError(path)
    return im > 0


def cldice(mask, gt, center):
    sk = skeletonize(mask)
    precision = (gt & sk).sum()/max(1, sk.sum())
    recall = (mask & center).sum()/max(1, center.sum())
    return float(2*precision*recall/max(1.e-8, precision+recall))


def audit(seq, pool, previous, current, data, masks, first=0,
          names=('rpca_combined', 'rpca_identity'), versions=('v3', 'v4')):
    ids, base, _, candidates = load(pool/seq, 'rpca')
    old_ids, old_base, v3, old = load(previous/seq, names[0])
    new_ids, new_base, v4, new = load(current/seq, names[1])
    check(np.array_equal(ids, old_ids) and np.array_equal(ids, new_ids), 'frame IDs changed')
    check(np.array_equal(base, old_base) and np.array_equal(base, new_base), 'base changed')
    valid = image(masks/(seq+'_valid_fov.png'))
    records = []
    scores = []
    for j, i in enumerate(ids.tolist()):
        if i < first:
            continue
        check((old[i] | new[i]) <= candidates[i], 'non-candidate link')
        y = image(data/seq/f'vessel_{i+1}.png')
        sk = skeletonize(y) & valid
        scores.append([cldice(a[j] & valid, y & valid, sk) for a in (v3, v4)])
        if not candidates[i]:
            continue
        before, ref, v3cc, v4cc = map(cc, (base[j], y, v3[j], v4[j]))
        for link in sorted(candidates[i]):
            (a, b), pixels = link
            idx = tuple(np.array(pixels).T)
            check(valid[idx].all() and valid[a] and valid[b], 'link outside valid region')
            segment = np.zeros_like(base[j])
            segment[idx] = True
            seen = set(np.unique(before[cv2.dilate(segment.astype('uint8'), np.ones((3, 3), np.uint8)) > 0]))
            check(before[a] and before[b] and before[a] != before[b], 'not a gap')
            check(seen - {0} == {before[a], before[b]}, 'unintended component touch')
            solo = cc(base[j] | segment)
            check(solo[a] == solo[b], 'link not connected')
            present3, present4 = link in old[i], link in new[i]
            check((v3cc[a] == v3cc[b]) == present3 and (v4cc[a] == v4cc[b]) == present4,
                  'disconnected path or alternate connection')
            hits = int(y[idx].sum())
            full = ref[a] != 0 and ref[a] == ref[b] and hits == len(pixels)
            tag = 'full' if full else ('miss' if hits == 0 else 'partial')
            records.append({'seq': seq, 'frame': i, 'ends': [a,b], 'pixels': pixels,
                            versions[0]: present3, versions[1]: present4, 'hits': hits,
                            'category': tag, 'same_component_'+versions[1]: bool(v4cc[a] == v4cc[b])})
    return records, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('pool', 'previous', 'current'):
        parser.add_argument('--'+flag, type=Path, default=Path('xca_v2/outputs/repair'))
    parser.add_argument('--data', type=Path, default=Path('datasets/RPCA_XCA_test'))
    parser.add_argument('--masks', type=Path, default=Path('xca_v2/outputs/masks'))
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    cases, metrics = [], []
    for f in sorted(args.current.glob('*/rpca_identity.npz')):
        seq = f.parent.name
        rows, results = audit(seq, args.pool, args.previous, args.current, args.data, args.masks, args.first)
        cases.extend(rows)
        metrics.extend(results)
        print(seq, len(results), 'frames', len(rows), 'candidates')
    check(metrics, 'no scored frames')
    print('V3/V4 clDice', np.mean(metrics, axis=0))
    for group, use in [('v3', lambda r: r['v3']), ('v4', lambda r: r['v4']),
                       ('lost', lambda r: r['v3'] and not r['v4']),
                       ('gained', lambda r: r['v4'] and not r['v3'])]:
        picked = list(filter(use, cases))
        print(group, len(picked), dict(Counter(r['category'] for r in picked)),
              'hits', sum(r['hits'] for r in picked), '/', sum(len(r['pixels']) for r in picked))
    for r in cases:
        if r['v3'] != r['v4']:
            print('change', r['seq'], r['frame'], r['pixels'][0], r['category'], 'in V4', r['v4'])
    if args.save:
        args.save.write_text(json.dumps(cases, indent=1)+'\n')
    print('PASS')


if __name__ == '__main__':
    main()
