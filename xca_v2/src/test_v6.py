"""Small deterministic XCA V6 tests. No clinical data or checkpoints needed."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from v6_restore import anchored, rim, windows, avoid_splits
from v6_contrast import refine
from v6_background import estimate


class GuardTests(unittest.TestCase):
    def test_disconnected_and_cross_tree(self):
        b = np.zeros((48,48),bool)
        b[8:36,5] = b[8:36,38] = True
        weak = np.zeros_like(b)
        weak[9,6:38] = True
        weak[17,6:22] = True
        weak[29,10:25] = True
        weak[34,6:38] = True
        out = anchored(b,weak)
        self.assertTrue(out[17,6:22].all())
        self.assertEqual(out.sum(),16)
        self.assertFalse(anchored(b,np.zeros_like(b)).any())
        self.assertFalse(anchored(np.zeros_like(b),weak).any())

    def test_rim_and_entrance(self):
        seq = np.zeros((3,128,128),bool)
        seq[:,:3] = True
        seq[:,:40,62:66] = True
        med = np.full((128,128),130.)
        med[:3] = 65
        drop = rim(med,seq)
        self.assertTrue(drop[:,:3,18:40].all())
        self.assertFalse(drop[:,:,62:66].any())
        self.assertFalse((drop & ~seq).any())

    def test_static_scene(self):
        x = np.full((6,48,48),147,dtype=np.uint8)
        x[:,:,8:11] = 121
        np.testing.assert_allclose(estimate(x),0,atol=1e-4)

    def test_cut_cannot_split_tree(self):
        b = np.zeros((24,24),bool)
        b[:20,4] = b[:20,19] = b[0,4:20] = True
        b[23,:] = True
        drop = b.copy()
        drop[1:23] = False
        safe = avoid_splits(b,drop)
        self.assertFalse(safe[0].any())
        self.assertTrue(safe[23].all())

    def test_inpaint_is_local(self):
        gray = np.full((48,48),135,np.uint8)
        valid = np.ones_like(gray,bool)
        valid[:4] = False
        v = np.zeros_like(valid)
        v[12:35,20:23] = True
        gray[v] = 95
        signed = np.zeros_like(gray,dtype=np.float32)
        from_mask = refine(gray,signed,v,valid)
        self.assertGreater(from_mask[v].mean(),30)
        self.assertFalse(from_mask[:8].any())
        self.assertFalse(from_mask[:,30:].any())
        self.assertFalse(signed.any())

    def test_overlapping_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/'chunks.json'
            items = []
            for start in (0,12):
                dst = root/f'{start}.npz'
                np.savez(dst,frame_ids=np.arange(start,start+20))
                items.append(dict(seq='test',chunk=str(dst),prior=str(root)))
            path.write_text(json.dumps(items))
            with self.assertRaises(ValueError):
                list(windows(path))
            items[1]['first'] = 20
            path.write_text(json.dumps(items))
            self.assertEqual(len(list(windows(path))),2)


if __name__ == '__main__':
    unittest.main()
