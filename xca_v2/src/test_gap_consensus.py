"""Regression tests for the V5 veto on synthetic skeletons."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eval_consensus import validate_suite
from gap_consensus import creates_unverified_fork, decide, distal_conflict, matched_node, run


class StaticWindow:
    def __init__(self):
        self.mask = np.zeros((3, 96, 96), dtype=bool)

    def move(self, points, source, target):
        return points.copy()


class GapConsensusTests(unittest.TestCase):
    def setUp(self):
        self.w = StaticWindow()
        self.w.mask[0, 48, 12:45] = True
        self.w.mask[0, 15:82, 48] = True
        self.row = dict(start=[48, 44], end=[48, 48], pixels=[[48, i] for i in range(45, 48)],
                        offsets=[1], short_offsets=[1], reason='tracked')
        self.a = np.array([[48, 44-i] for i in range(11)])
        self.b = np.array([[48+i, 48] for i in range(11)])

    def test_new_unsupported_tee(self):
        self.w.mask[1] = self.w.mask[0]
        conflict = creates_unverified_fork(self.w, 0, 1, self.row, self.a, self.b)
        self.assertEqual(conflict['reason'], 'unsupported_new_fork')
        self.assertFalse(self.w.mask[0, 48, 46])

    def test_matched_tee_retained(self):
        self.w.mask[1] = self.w.mask[0]
        self.w.mask[1, 48, 45:48] = True
        self.assertIsNone(creates_unverified_fork(self.w, 0, 1, self.row, self.a, self.b))

    def test_arms_must_be_bijective_and_nearby(self):
        p = np.array([30, 20])
        arms = np.array([[0., -1.], [0., 1.], [1., 0.]])
        self.assertTrue(matched_node(arms, p, [(p+1, arms[[2, 1, 0]])]))
        self.assertFalse(matched_node(arms, p, [(p+1, arms[[2, 1, 1]])]))
        self.assertFalse(matched_node(arms, p, [(p+4, arms)]))

    def test_missing_middle_and_large_drift(self):
        self.w.mask[2, 54, 10:48] = True
        conflict = distal_conflict(self.w, 0, 2, [self.a])
        self.assertEqual(conflict['reason'], 'distal_drift')
        self.assertAlmostEqual(conflict['distance'], 6)
        self.w.mask[1] = self.w.mask[0]
        self.assertIsNone(distal_conflict(self.w, 0, 2, [self.a]))

    def test_no_veto_on_missing_or_nearby_witness(self):
        self.assertIsNone(distal_conflict(self.w, 0, 2, [self.a]))
        self.w.mask[2, 49, 10:48] = True
        self.assertIsNone(distal_conflict(self.w, 0, 2, [self.a]))

    def test_protected_paths(self):
        for update in [dict(reason='same_fork_arm'), dict(offsets=[1, 2])]:
            result = decide(self.w, 0, dict(self.row, **update))
            self.assertTrue(result['retain'])
            self.assertEqual(result['evidence'], 'unchanged')

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            decide(self.w, 0, dict(self.row, offsets=[-1]))

    def test_reject_partial_expansion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for seq, start in [('427-42-1', 20), ('545-16-1', 40), ('416-21-1', 40)]:
                (root/seq).mkdir()
                paths.append(root/seq/'rpca_consensus.npz')
                np.savez(paths[-1], frame_ids=np.arange(start, start+20))
            validate_suite(paths, 'expansion', 0)
            with self.assertRaisesRegex(ValueError, 'sequence set mismatch'):
                validate_suite(paths[:-1], 'expansion', 0)
            np.savez(paths[-1], frame_ids=np.arange(39, 59))
            with self.assertRaisesRegex(ValueError, 'frame IDs mismatch'):
                validate_suite(paths, 'expansion', 0)

    def test_require_tail_cutoff(self):
        with self.assertRaisesRegex(ValueError, 'requires --first 20'):
            validate_suite([], 'tail', 0)

    def test_inconsistent_prior_is_rejected(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            frame = np.zeros((1, 512, 512), dtype=bool)
            np.savez(p/'input.npz', frame_ids=[0], vessel_cont=frame)
            np.savez(p/'temporal.npz', valid=~frame[0])
            np.savez(p/'rpca_identity.npz', frame_ids=[0], before=frame,
                     added=frame, after=~frame)
            with self.assertRaisesRegex(ValueError, 'invalid V4 masks'):
                run(p/'input.npz', p, p, p)


if __name__ == '__main__':
    unittest.main()
