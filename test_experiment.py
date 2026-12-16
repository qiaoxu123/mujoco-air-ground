import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import mujoco as mj
import numpy as np

from experiment import MODES, benchmark, drive, episode, observe, scout
from run import play, pose
from scene import build


class NavigationTests(unittest.TestCase):
    def test_visibility(self):
        for lane in range(3):
            model = build(lane)
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            for aerial in (True, False):
                self.assertFalse(observe(model, data, aerial).any())
            data.qpos[4] = 7
            data.qpos[1] = 7
            mj.mj_forward(model, data)
            expected = [-1]*3
            expected[lane] = 1
            np.testing.assert_array_equal(observe(model, data, True), expected)
            np.testing.assert_array_equal(observe(model, data, False), [0, expected[1], 0])

    def test_limits(self):
        rng = np.random.default_rng(4)
        p = np.zeros(2)
        for _ in range(20):
            self.assertLessEqual(np.linalg.norm(scout(p, np.zeros(3), rng)), 4.00001)
            self.assertLessEqual(np.linalg.norm(drive(p, p, (5, 10), rng)), 1.95001)

    def test_counterfactual(self):
        silent, a = episode(1, "silent", record=True)
        active, b = episode(1, "active", record=True)
        self.assertEqual(silent["lane"], active["lane"])
        self.assertLess(active["calls"], silent["calls"])
        self.assertLess(active["info_s"], silent["info_s"])
        np.testing.assert_allclose([f[0][3:] for f in a[:len(b)]], [f[0][3:] for f in b])
        delayed, c = episode(1, "active", delay=201, record=True)
        np.testing.assert_allclose([f[0] for f in a], [f[0] for f in c])
        self.assertEqual(delayed["calls"], silent["calls"])

    def test_replay(self):
        row, frames = episode(0, "active", record=True, limit=3)
        self.assertFalse(row["success"])
        model = build(row["lane"])
        data = mj.MjData(model)
        pose(model, data, frames, .1)
        np.testing.assert_allclose(data.qpos, (frames[0][0]+frames[1][0])/2)
        pose(model, data, frames, 50)
        np.testing.assert_allclose(data.qpos, frames[-1][0])

    def test_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.csv"
            rows = benchmark(3, 1, path)
            self.assertEqual(len(path.read_text().splitlines()), 1+3*len(MODES))
            self.assertTrue(all(r["success"] and not r["contact"] for r in rows))

    def test_viewer_keys(self):
        viewer = MagicMock()
        viewer.is_running.side_effect = [True, False]

        def launch(model, data, key_callback):
            key_callback(ord("C"))
            key_callback(ord("1"))
            return MagicMock(__enter__=lambda _: viewer)

        with patch("mujoco.viewer.launch_passive", launch):
            play(1, "active", 4, 1)
        viewer.sync.assert_called_once()
        self.assertEqual(viewer.cam.fixedcamid, build(0).cam("aerial").id)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            build(3)
        with self.assertRaises(ValueError):
            episode(0, "missing")
        with self.assertRaises(ValueError):
            episode(0, "active", -1)
        with self.assertRaises(ValueError):
            benchmark(0, 1, "unused.csv")


if __name__ == "__main__":
    unittest.main()
