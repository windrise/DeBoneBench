"""Small, synthetic regression checks. No clinical data or checkpoint needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from xca_io import load_sequence
from xca_multiframe_repair import bridge, corroborate, select_bridges


class TestXCA(unittest.TestCase):
    def test_no_reference_io(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / "example"
            folder.mkdir()
            for i in range(1, 4):
                self.assertTrue(cv2.imwrite(str(folder / f"ori_{i}.png"),
                                            np.full((512, 512), i, np.uint8)))
                for prefix in ("vessel", "background"):
                    (folder / f"{prefix}_{i}.png").write_bytes(b"do not read")
            read = cv2.imread

            def guard(path, *args, **kwargs):
                self.assertTrue(Path(path).name.startswith("ori_"))
                return read(path, *args, **kwargs)

            with patch.object(cv2, "imread", guard):
                data = load_sequence("example", data_root=root)
            self.assertIsNone(data["gt_ves"])
            self.assertIsNone(data["gt_bg"])
            self.assertEqual(data["ori"][:, 0, 0].tolist(), [1, 2, 3])

    def test_gap_and_neighbor(self):
        base = np.zeros((512, 512), bool)
        base[250:255, 40:230] = True
        base[250:255, 234:380] = True
        full = base.copy()
        full[250:255, 230:234] = True
        prob = base.astype(np.float32) * 1.4
        prob[full & ~base] = 0.89
        temp = full.astype(np.float32)
        original = base.copy()
        _, proposals = bridge(base, prob, temp, temp, np.ones_like(base))
        extra, links = select_bridges(base, proposals, temp)
        self.assertEqual(len(links), 1)
        self.assertFalse((extra & ~full).any())
        self.assertFalse((base & extra).any())
        self.assertTrue(np.array_equal(base, original))
        self.assertEqual(cv2.connectedComponents((base | extra).astype(np.uint8))[0], 2)
        link, kept = corroborate(base, links, np.stack([1.4 * temp, prob, 1.4 * temp]), 1)
        self.assertEqual(len(kept), 1)
        self.assertTrue(np.array_equal(extra, link))
        none, kept = corroborate(base, links, np.stack([prob]), 0)
        self.assertFalse(none.any())
        self.assertFalse(kept)
        self.assertFalse(select_bridges(base, proposals, 0 * temp)[1])

    def test_blank(self):
        a = np.zeros((512, 512), dtype=np.float32)
        self.assertFalse(bridge(a > 0, a, a, a, a == 0)[1])


if __name__ == "__main__":
    unittest.main()
