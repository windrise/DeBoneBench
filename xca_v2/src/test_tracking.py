"""Regression tests for XCA frame alignment, tracking and maskless baselines."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import baselines_xca as baselines
from track_gaps import on_track, recover_supported, track_frame
from xca_io import load_sequence


class TestTracking(unittest.TestCase):
    def test_missing_or_mixed_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / 'test'
            seq.mkdir()
            for name in ('ori_1.png', 'ori_3.png'):
                (seq / name).touch()
            with self.assertRaisesRegex(ValueError, 'consecutive'):
                load_sequence('test', root)
            (seq / 'ori_3.png').rename(seq / 'IMG002.png')
            with self.assertRaisesRegex(ValueError, 'consecutive'):
                load_sequence('test', root)

    def test_path_cannot_collapse_or_cross_a_gap(self):
        track = np.array([[32, i] for i in range(20, 40)])
        z = np.zeros((64, 64, 2), dtype=np.float32)
        v = np.zeros((64, 64), dtype=bool)
        v[32, 20:40] = True
        self.assertTrue(on_track(track, z, z, v))
        v[32, 26:32] = False
        self.assertFalse(on_track(track, z, z, v))
        # Contract by 2x with an exact inverse field.
        a, b = z.copy(), z.copy()
        a[..., 0] = (30 - np.arange(64)) / 2.
        b[..., 0] = np.arange(64) - 30
        self.assertFalse(on_track(track, a, b, np.ones_like(v)))

    def test_short_confirmation_needs_both_signals(self):
        self.assertFalse(recover_supported({'motion': 2.}, [], 10.))
        self.assertFalse(recover_supported({'motion': .6}, [1], 10.))
        self.assertFalse(recover_supported({'motion': 2.}, [1], 1.))
        self.assertTrue(recover_supported({'motion': 1.}, [-1], 9.))

    def test_tracked_gap_on_original_predictions(self):
        template = np.zeros((128, 128), dtype=np.float32)
        template[62:67, 12:109] = 1.5
        prob = np.stack([template]*3)
        prob[1, 62:67, 59:64] = .85
        raw = np.where(template > 0, 70, 130).astype('uint8')
        link = dict(start=[64, 56], end=[64, 66],
                    pixels=[[64, x] for x in range(59, 64)], motion=1.2)
        result = track_frame([link], prob, 1, raw)[0]
        self.assertTrue(result['accepted'])
        self.assertEqual(result['offsets'], [-1, 1])
        self.assertFalse(track_frame([link], prob[1:2], 0, raw)[0]['accepted'])

    def test_baselines_run_without_masks_or_reference_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'raw' / 's'
            folder.mkdir(parents=True)
            for i in range(1, 6):
                frame = np.full((512, 512), 135, dtype=np.uint8)
                frame[100:300, 90+i*3:95+i*3] = 70
                cv2.imwrite(str(folder / f'ori_{i}.png'), frame)
            with patch.object(baselines, 'OUT_ROOT', root / 'result'), patch.object(
                    baselines, 'load_sequence', lambda s: load_sequence(s, root / 'raw')):
                baselines.run_fast_baselines(['s'])
                baselines.run_reg_baselines(['s'])
            self.assertFalse((root / 'result' / 'masks').exists())
            files = list((root / 'result' / 'baselines').glob('*/s.npz'))
            self.assertEqual(len(files), 5)
            for f in files:
                with np.load(f, allow_pickle=False) as z:
                    self.assertTrue(np.isfinite(z['vessel_cont']).all())


if __name__ == '__main__':
    unittest.main()
