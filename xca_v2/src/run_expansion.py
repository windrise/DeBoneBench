"""Run the fixed three-window XCA expansion. No reference images are loaded."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import rpca_v2_runner as rpca
from fork_identity import run as verify_forks
from gap_consensus import run as filter_gaps
from track_gaps import run as track
from xca_io import DATA_ROOT, OUT_ROOT
from xca_multiframe_repair import run as make_base


WINDOWS = [('427-42-1', 20), ('545-16-1', 40), ('416-21-1', 40)]
MODE = 'author_batch_stats'
ROWS = (0, 4, 8, 12)


def band(args):
    seq, start, tag, row = args
    rpca.run_row_band(seq, start, row, row+4, MODE, tag, 2)


def predict(seq, start, out):
    tag = f'{seq}_f{start:02d}_{start+19:02d}'
    parts = rpca.RPCA_V2_DIR/'parts'/tag
    chunk = rpca.RPCA_V2_DIR/'chunks'/(tag+'.npz')
    if parts.exists() or chunk.exists() or out.exists():
        raise FileExistsError(f'Archive previous patches, scores and repairs for {tag} first')
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(band, [(seq, start, tag, b) for b in ROWS]))
    for b in ROWS:
        with np.load(parts/f'r{b:02d}_{b+4:02d}.npz', allow_pickle=False) as z:
            if (str(z['seq']) != seq or int(z['start_frame']) != start
                    or int(z['n_patches']) != 64 or str(z['bn_mode']) != MODE):
                raise ValueError(f'Mismatched patch set for {tag} at row {b}')
    rpca.merge_parts(tag, seq, start, MODE)
    with np.load(chunk, allow_pickle=False) as z:
        if not np.array_equal(z['frame_ids'], np.arange(start, start+20)):
            raise ValueError(f'Incorrect frames for {tag}')
    make_base(DATA_ROOT/seq, out, chunk, skip_baseline=True)
    track(DATA_ROOT/seq, chunk, out, out)
    verify_forks(chunk, out, out, out)
    filter_gaps(chunk, out, out, out)


if __name__ == '__main__':
    for seq, start in WINDOWS:
        predict(seq, start, OUT_ROOT/'expansion'/seq)
