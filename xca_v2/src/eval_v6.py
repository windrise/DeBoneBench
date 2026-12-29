"""Offline paired evaluation of frozen XCA V6 outputs, including topology checks."""
from pathlib import Path
import argparse
from collections import Counter
import json

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from eval_identity import cc, check, cldice, image, load
from v6_restore import windows

cv2.setNumThreads(1)


def stats(pred, gt, center, thin):
    recall = (thin & pred).sum()/max(1,thin.sum())
    dice = 2*(pred & gt).sum()/max(1,gt.sum()+pred.sum())
    return [float(dice),cldice(pred,gt,center),float(recall)]


def topology(v5, base, final):
    # Compare the containment of components on surviving V5 pixels.
    old, middle, new = map(cc, (v5,base,final))
    pairs = np.unique(old[base].astype(np.int64)*(new.max()+1)+new[base])
    check(len(pairs) == new.max(), 'growth merged V5 components or created an island')
    check(middle.max() == new.max(), 'growth merged components after rim removal')
    return int(len(pairs)-np.unique(old[base]).size)


def report(name, rows):
    scores = np.asarray([r['metrics'] for r in rows])
    delta = scores[:,-1,1]-scores[:,0,1]
    sums = np.sum([r['pixels'] for r in rows],axis=0)
    print(name,len(rows),'D/cl/thin',np.round(scores.mean(0),6).tolist(),
          'cutTP/FP growTP/FP',sums.tolist(),'cl+/-',int(sum(delta>0)),int(sum(delta<0)),
          'splits',sum(r['splits'] for r in rows),
          dict(Counter(tag for r in rows for tag in r['links'])),flush=True)


def audit(data, masks, manifest, out, report_json):
    all_rows = []
    for seq, chunk, prior, ids, first, name in windows(manifest):
        frame_ids, before, v5, links = load(prior,'rpca_consensus')
        valid = image(masks/(seq+'_valid_fov.png'))
        check(np.array_equal(ids,frame_ids), 'different source windows')
        with np.load(out/name,allow_pickle=False) as z:
            take = ids >= first
            check(str(z['sequence']) == seq and np.array_equal(z['frame_ids'],ids[take]),
                  'different output windows')
            removed, grown, final = (z[k] for k in ('removed','grown','after'))
            check(all(a.shape == v5[take].shape and a.dtype == bool for a in (removed,grown,final)),
                  'invalid result format')
            check(not (removed & ~before[take]).any() and not (grown & v5[take]).any()
                  and not (final & ~z['valid']).any()
                  and np.array_equal(final,(v5[take] & ~removed) | grown), 'invalid deltas')
        audit_path = prior/'consensus_audit.json'
        audit_rows = json.loads(audit_path.read_text())
        rows = []
        for j, i in enumerate(ids[take].tolist()):
            prev = v5[i-int(ids[0])]
            base = prev & ~removed[j]
            splits = topology(prev,base,final[j])
            g = image(data/seq/f'vessel_{i+1}.png')
            center = skeletonize(g) & valid
            thin = center & (distance_transform_edt(g) <= 2)
            gt = g & valid
            sc = [stats(m & valid,gt,center,thin) for m in (prev,base,final[j])]
            for link in audit_rows[str(i)]:
                if not link['retain']:
                    a, b = tuple(link['start']), tuple(link['end'])
                    old_cc, new_cc = cc(prev), cc(final[j])
                    check(old_cc[a] != old_cc[b], 'V5 already bypasses rejected link')
                    check(new_cc[a] == 0 or new_cc[a] != new_cc[b], 'bypass of rejected link')
            tags = []
            if links[i]:
                truth, pred = cc(g), cc(final[j])
                for (a,b), pixels in sorted(links[i]):
                    idx = tuple(np.asarray(pixels).T)
                    check(pred[a] > 0 and pred[a] == pred[b] and final[j][idx].all(),
                          'V5 repair lost')
                    hits = g[idx].sum()
                    full = hits == len(pixels) and truth[a] > 0 and truth[a] == truth[b]
                    tags.append('full' if full else 'miss' if not hits else 'partial')
            counts = [int((m & valid & target).sum()) for m in (removed[j],grown[j])
                      for target in (g,~g)]
            rows.append(dict(seq=seq,frame=i,links=tags,metrics=sc,pixels=counts,splits=splits))
        report(name,rows)
        all_rows.extend(rows)
    report('TOTAL',all_rows)
    with report_json.open('x') as f:
        json.dump(all_rows,f,indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('data','masks','manifest','out','report_json'):
        ap.add_argument(key,type=Path)
    audit(**vars(ap.parse_args()))
