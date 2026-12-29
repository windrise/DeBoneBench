"""Synthetic branch-identity and regression tests. No private images needed."""
import unittest

import cv2
import numpy as np

from fork_identity import Window, directions, identity, key
from skimage.morphology import skeletonize


def fork_image():
    y = np.zeros((96, 96), np.uint8)
    for end in ((48, 9), (19, 80), (77, 80)):
        cv2.line(y, (48, 48), end, 1, 1)
    return y


def decision(source, witness, jump, middle=None):
    class Stationary(Window):
        def move(self, points, s, t):
            return points.copy()

    window = Stationary(1.5*np.stack([source, witness if middle is None else middle, witness]))
    row = dict(accepted=jump, recovered=False, offsets=[2 if jump else 1],
               short_offsets=[] if jump else [1], motion=1.25,
               start=[40, 48], end=[32, 48], pixels=[[i, 48] for i in range(39, 32, -1)])
    return window.decide(0, row)


class TestForkIdentity(unittest.TestCase):
    def test_assignment_is_bijective_even_when_order_changes(self):
        p = np.array([24, 24])
        arms = np.array([[-1., 0.], [.6, -.8], [.6, .8]])
        gap = np.array([12, 24])
        match = identity((p, arms), (p, arms[[1,2,0]]), p, gap, gap)
        self.assertEqual(match['match'], [2, 0, 1])
        self.assertIsNone(identity((p, arms), (p, arms[[0,1,1]]), p, gap, gap))
        self.assertIsNone(identity((p, arms), (p, arms), p, gap, np.array([30, 32])))
        self.assertIsNone(identity((p, arms), (p, arms), p + 8, gap, gap))

    def test_short_spur_and_crossing_are_not_a_fork(self):
        im = np.zeros((96, 96), np.uint8)
        im[:, 48] = 1
        im[48, 48:53] = 1
        self.assertIsNone(directions(skeletonize(im > 0), np.array([48,48])))
        im[48, :] = 1
        self.assertIsNone(directions(skeletonize(im > 0), np.array([48,48])))

    def test_disconnected_branch_is_not_an_arm(self):
        im = np.zeros((96, 96), np.uint8)
        im[:, 48] = 1
        im[48, 51:60] = 1
        self.assertIsNone(directions(im > 0, np.array([48, 48])))

    def test_restore_only_existing_arm(self):
        full = fork_image()
        broken = full.copy()
        broken[33:40, 48] = 0
        self.assertEqual(decision(broken, full, False)['reason'], 'same_fork_arm')
        straight = np.zeros_like(full)
        straight[:, 48] = 1
        self.assertFalse(decision(broken, straight, False)['keep'])

    def test_conflict_requires_two_witnesses(self):
        full = fork_image()
        plain = np.zeros_like(full)
        plain[:, 48] = 1
        self.assertEqual(decision(plain, full, True)['reason'], 'unmatched_fork')
        self.assertTrue(decision(plain, full, True, middle=plain)['keep'])
        self.assertTrue(decision(full, full, True)['keep'])
        self.assertTrue(decision(plain, plain, True)['keep'])

    def test_direction_invariant_link_ids(self):
        a = dict(start=[1,2], end=[2,6], pixels=[[1,3],[1,4],[2,5]])
        b = dict(start=a['end'], end=a['start'], pixels=a['pixels'][::-1])
        self.assertEqual(key(a), key(b))
        b['pixels'][0] = [3,5]
        self.assertNotEqual(key(a), key(b))


if __name__ == '__main__':
    unittest.main()
