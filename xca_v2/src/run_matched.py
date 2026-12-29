"""Run matched windows from the repository root with existing trusted weights."""
from pathlib import Path
from rpca_v2_runner import run_row_band, merge_parts, merge_seq_538
from xca_io import DATA_ROOT, OUT_ROOT
from xca_multiframe_repair import run
from track_gaps import run as track
from fork_identity import run as verify_forks
from gap_consensus import run as filter_gaps

WINDOWS = [('416-21-1', 20), ('427-42-1', 0), ('538-10-1', 0), ('545-16-1', 20)]
MODE = 'author_batch_stats'


def main():
    for seq, first in WINDOWS + [('538-10-1', 12)]:
        tag = f'{seq}_f{first:02d}_{first+19:02d}'
        # Refuse stale patches, whose parameters could differ.
        if (OUT_ROOT / 'rpca_v2' / 'parts' / tag).exists():
            raise FileExistsError(f'Use a new output directory or archive the previous run of {tag}')
        for row in range(0, 16, 4):
            run_row_band(seq, first, row, row + 4, MODE, tag, 2)
        merge_parts(tag, seq, first, MODE)
    merge_seq_538(MODE)
    for seq, first in WINDOWS:
        path = OUT_ROOT / 'rpca_v2' / 'chunks' / f'{seq}_f{first:02d}_{first+19:02d}.npz'
        out = OUT_ROOT / 'repair' / seq
        run(DATA_ROOT / seq, out, path)
        track(DATA_ROOT / seq, path, out, out)
        verify_forks(path, out, out, out)
        filter_gaps(path, out, out, out)


if __name__ == '__main__':
    main()
