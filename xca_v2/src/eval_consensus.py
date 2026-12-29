"""Offline paired V4 vs V5 audit after freezing all candidate decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from eval_identity import audit, check


def report(rows, metrics, name):
    print(name, 'frames', len(metrics), 'candidates', len(rows))
    if not metrics:
        raise ValueError('no scored frames')
    for version in ('v4', 'v5'):
        chosen = [r for r in rows if r[version]]
        print(version, len(chosen), dict(Counter(r['category'] for r in chosen)),
              'pixels', sum(r['hits'] for r in chosen), '/', sum(len(r['pixels']) for r in chosen))
    changed = [r for r in rows if r['v4'] != r['v5']]
    check(not any(r['v5'] for r in changed), 'V5 introduced an extra link')
    full = [r for r in rows if r['v4'] and r['category'] == 'full']
    print('preserved', sum(r['v5'] for r in full), '/', len(full),
          'removed', dict(Counter(r['category'] for r in changed)))
    print('clDice', np.round(np.mean(metrics, axis=0), 8))


def evaluate(pool, previous, current, data, masks, first=0, save=None):
    records, metrics, seen = [], [], set()
    for f in sorted(current.glob('*/rpca_consensus.npz')):
        seq = f.parent.name
        rows, scores = audit(seq, pool, previous, current, data, masks, first,
                             names=('rpca_identity', 'rpca_consensus'),
                             versions=('v4', 'v5'))
        report(rows, scores, seq)
        for row in rows:
            tag = (seq, row['frame'], tuple(map(tuple, row['ends'])), tuple(map(tuple, row['pixels'])))
            check(tag not in seen, 'duplicate candidate ID')
            seen.add(tag)
            if row['v4'] != row['v5']:
                print('changed', seq, row['frame'], row['pixels'][0], row['category'],
                      'connected in V5', row['same_component_v5'])
        records.extend(rows)
        metrics.extend(scores)
    report(records, metrics, 'ALL')
    if save:
        save.write_text(json.dumps(records, indent=1)+'\n')
    return records, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('pool', 'previous', 'current'):
        parser.add_argument('--'+field, type=Path, default=Path('xca_v2/outputs/repair'))
    parser.add_argument('--data', type=Path, default=Path('datasets/RPCA_XCA_test'))
    parser.add_argument('--masks', type=Path, default=Path('xca_v2/outputs/masks'))
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--save', type=Path)
    evaluate(**vars(parser.parse_args()))
