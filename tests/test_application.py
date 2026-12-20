"""Offline checks. Run with python -m unittest -v test_v6_2"""

import unittest

import cv2
import numpy as np

from smart_traffic import engine as st


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.cal = {
            "metres": 12,
            "gates": [[[0.1, 0.4], [0.9, 0.4]], [[0.1, 0.7], [0.9, 0.7]]],
        }
        self.data = {
            "size": [1000, 1000],
            "fps": 20,
            "times": [i / 20 for i in range(41)],
            "frames": [
                [
                    [1, 2, 250, 100 + 15 * i, 350, 250 + 15 * i],
                    [2, 2, 620, 100 + 15 * i, 720, 250 + 15 * i],
                    [3, 2, 400, 700 - 15 * i, 500, 850 - 15 * i],
                ]
                for i in range(41)
            ],
        }

    def test_both_directions_simultaneous(self):
        counts, speeds, _ = st.analyze(self.data, self.cal)
        self.assertEqual(len(counts), 3)
        self.assertEqual(counts[3]["direction"], "UP")
        self.assertEqual(counts[2]["direction"], "DOWN")
        self.assertEqual(len(speeds), 3)
        for s in speeds.values():
            self.assertAlmostEqual(s["travel_seconds"], 1)
            self.assertEqual(s["speed_kmh"], 43.2)

    def test_seconds_only(self):
        self.cal["metres"] = None
        self.assertIsNone(st.analyze(self.data, self.cal)[1][1]["speed_kmh"])

    def test_missed_gate(self):
        for i in range(15):
            self.data["frames"][i] = []
        counts, speeds, _ = st.analyze(self.data, self.cal)
        self.assertIn(1, counts)
        self.assertNotIn(1, speeds)

    def test_tracking_gap(self):
        for i in range(15, 24):
            self.data["frames"][i] = []
        self.assertEqual(st.analyze(self.data, self.cal)[1], {})

    def test_invalid_distance_and_lines(self):
        for m in [0, -10, float("nan")]:
            with self.assertRaises(ValueError):
                st.make_lines(dict(self.cal, metres=m), [100, 100])
        with self.assertRaises(ValueError):
            st.make_lines(dict(self.cal, gates=self.cal["gates"][::-1]), [100, 100])

    def test_partial_gate_and_jitter(self):
        line = np.array([[10, 50], [90, 50]], float)
        for x, expected in [(50, 1), (95, 0)]:
            state = {}
            hits = [
                st.gate_hit(state, 1, np.array([x, y]), i / 20, line, 3)
                for i, y in enumerate([40, 49, 51, 49, 50, 55, 52, 49, 52])
            ]
            hits = [v for v in hits if v]
            self.assertEqual(len(hits), expected)
            if expected:
                self.assertAlmostEqual(hits[0][1], 0.20)

    def test_regions(self):
        p = np.eye(len(st.REGIONS))
        for name in ("Turkey", "France", "Germany", "United Kingdom", "Spain"):
            a = p[st.REGIONS.index(name)]
            self.assertEqual(st.decide([a, a])[0], name)
            self.assertEqual(st.decide([a])[0], "Unknown")
            self.assertEqual(st.decide([a, p[0]])[0], "Unknown")
        self.assertEqual(st.decide([])[0], "Unknown")

    def test_edges_and_sharpness(self):
        img = np.zeros((66, 260, 3), np.uint8)
        cv2.fillConvexPoly(
            img, np.int32([[14, 16], [239, 6], [247, 48], [10, 58]]), (255, 255, 255)
        )
        cv2.putText(img, "TEST 21", (47, 46), 0, 1, (0, 0, 0), 2)
        rect, mode = st.rectify(img, [10, 6, 247, 58])
        self.assertEqual(mode, "perspective")
        self.assertGreater(rect.shape[1], 200)
        self.assertGreater(
            st.quality(img, 0.8), st.quality(cv2.GaussianBlur(img, (13, 13), 4), 0.8)
        )
        self.assertEqual(st.rectify(img * 0, [10, 6, 247, 58])[1], "original")

    def test_frame_ranking(self):
        bank = []
        for i, q in enumerate([1, 8, 2, 3, 4, 5, 6, 7, 2, 1]):
            st.keep_best(bank, {"frame": i, "quality": q}, 2)
        self.assertEqual(bank[0]["frame"], 1)
        self.assertLessEqual(len(bank), 5)


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from smart_traffic import dashboard as ui

        cls.ui = ui
        cls.app = ui.QApplication.instance() or ui.QApplication([])
        cls.root = ui.ROOT

    @classmethod
    def tearDownClass(cls):
        cls.ui.ROOT = cls.root

    def setUp(self):
        import tempfile
        from pathlib import Path

        self.tmp = tempfile.TemporaryDirectory()
        self.ui.ROOT = Path(self.tmp.name)
        self.path = self.ui.ROOT / "outputs" / "v5" / "sample"
        self.path.mkdir(parents=True)
        st.dump(self.path / "summary.json", dict(frames=20, fps=10, mode="demo_assumed"))
        st.dump(self.path / "current_gates.json", dict(validated=True, limit=25, metres=10))
        st.write_results(
            self.path,
            {
                1: dict(
                    vehicle_id=1,
                    frame_number=11,
                    direction="DOWN",
                    vehicle_class="Car",
                    timestamp_seconds=1.0,
                    speed_mode="demo_assumed",
                )
            },
            {1: dict(speed_kmh=36, travel_seconds=1, speed_frame=11)},
            {},
        )
        wr = cv2.VideoWriter(
            str(self.path / "dashboard.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10,
            (160, 90),
        )
        self.assertTrue(wr.isOpened())
        for i in range(20):
            wr.write(np.full((90, 160, 3), i, np.uint8))
        wr.release()

    def tearDown(self):
        self.tmp.cleanup()

    def test_alert_safety(self):
        s = self.ui.Session(self.path)
        self.assertFalse(s.flag(s.rows[0]))
        st.dump(
            self.path / "summary.json",
            dict(frames=20, fps=10, mode="measured_distance"),
        )
        s = self.ui.Session(self.path)
        self.assertTrue(s.flag(s.rows[0]))
        st.dump(self.path / "current_gates.json", dict(validated=False, limit=25, metres=10))
        s = self.ui.Session(self.path)
        self.assertFalse(s.flag(s.rows[0]))

    def test_pdf_and_totals(self):
        s = self.ui.Session(self.path)
        self.assertEqual(sum(s.histogram()[1]), 1)
        self.assertEqual(s.breakdown()["Car"], 1)
        self.ui.report(s, self.path / "report.pdf")
        self.assertTrue((self.path / "report.pdf").read_bytes().startswith(b"%PDF"))

    def test_history_seek_and_loop(self):
        import time

        w = self.ui.Dashboard()
        try:
            self.assertEqual(w.s.path, self.path)
            w.history.search.setText("truck")
            self.assertEqual(w.history.table.rowCount(), 0)
            w.history.search.setText("car")
            self.assertEqual(w.history.table.rowCount(), 1)
            w.seek(10)
            self.assertEqual(w.monitor.frame, 11)
            for enabled in [True, False]:
                w.loop.setChecked(enabled)
                w.run()
                w.clock0 = time.perf_counter() - 10
                w.tick()
                self.assertEqual(w.index, 0 if enabled else 19)
                self.assertEqual(w.playing, enabled)
        finally:
            w.close()


if __name__ == "__main__":
    unittest.main()
