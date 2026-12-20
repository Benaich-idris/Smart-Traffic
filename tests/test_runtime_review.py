import unittest
import numpy as np
from smart_traffic.runtime import prefetched, scan_due
from smart_traffic.review import paint_like, links, timing_checks


class UpgradeTests(unittest.TestCase):
    def test_adaptive(self):
        line = [[0, 0.8], [1, 0.6]]
        close = [[1, 2, 300, 400, 700, 700]]
        far = [[2, 2, 150, 40, 260, 250]]
        self.assertTrue(scan_due(3, close, 1000, 1000, line, 2))
        self.assertFalse(scan_due(3, far, 1000, 1000, line, 2))
        self.assertTrue(scan_due(3, far, 1000, 1000, line, 1))
        self.assertFalse(scan_due(3, [], 1000, 1000, line, 1))

    def test_paint(self):
        img = np.full((66, 250, 3), (10, 188, 234), np.uint8)
        sample = {"box": [10, 10, 240, 56], "confidence": 0.53}
        self.assertTrue(paint_like(img, sample))
        img[10:56, 10:240] = (195, 200, 200)
        self.assertFalse(paint_like(img, sample))

    def setUp(self):
        self.data = {
            "size": [500, 400],
            "times": [i / 20 for i in range(16)],
            "fps": 20,
            "frames": [[[1 if i < 6 else 2, 2, 130, 150, 330, 290]] for i in range(16)],
        }
        self.counts = {2: {"frame_number": 14, "direction": "DOWN"}}
        self.pools = {1: [{"frame": i, "confidence": 0.75} for i in [3, 5]]}

    def test_single_link(self):
        self.assertEqual(links(self.data, self.counts, self.pools)[2][0], 1)
        self.pools[2] = self.pools[1]
        self.assertFalse(links(self.data, self.counts, self.pools))

    def test_ambiguous_link(self):
        self.counts[3] = self.counts[2]
        for f in self.data["frames"][6:]:
            f.append([3, *f[0][1:]])
        self.assertFalse(links(self.data, self.counts, self.pools))

    def test_counted_track_never_donates(self):
        self.counts[1] = {"frame_number": 4, "direction": "DOWN"}
        self.assertFalse(links(self.data, self.counts, self.pools))

    def test_clipped_speed(self):
        self.data["frames"][12][0][4] = 500
        speeds = {
            2: dict(
                direction="DOWN",
                entry_seconds=0.35,
                exit_seconds=0.6,
                travel_seconds=0.25,
                speed_kmh=144,
            )
        }
        timing_checks(self.data, speeds, self.counts)
        self.assertIsNone(speeds[2]["speed_kmh"])
        self.assertEqual(speeds[2]["travel_seconds"], 0.25)
        self.assertIn("clipped", speeds[2]["speed_note"])

    def test_prefetch(self):
        class Reader:
            pos = 0

            def read(self):
                self.pos += 1
                return self.pos <= 16, self.pos

            def get(self, prop):
                return self.pos * 50

        with prefetched(Reader()) as stream:
            self.assertEqual(list(stream), [(i / 20, i) for i in range(1, 17)])
        with prefetched(Reader()) as stream:
            self.assertEqual(next(stream), (0.05, 1))

    def test_decode_failure_propagates(self):
        class Reader:
            def read(self):
                raise ValueError("decode")

        with self.assertRaisesRegex(ValueError, "decode"):
            with prefetched(Reader()) as stream:
                list(stream)
