"""Tests for near-field geometry and optional line matching, using no filmed data."""

import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import button
import camera
import closeup
import cylinder
import highlights
import penlifts
import poetry
from media import Video
from pipeline import edit_payload, encode
from recognize import get_bank
from server import rank


class Imaging(unittest.TestCase):
    def test_high_bit_depth(self):
        class Cap:
            def __init__(self, tag):
                self.tag = tag

            def get(self, prop):
                self_prop = cv.CAP_PROP_CODEC_PIXEL_FORMAT
                if prop != self_prop:
                    raise AssertionError("unexpected video query")
                return int.from_bytes(self.tag, "little")

        self.assertTrue(highlights.high_depth(Cap(b"Y3\x0b\x0a")))
        self.assertTrue(highlights.high_depth(Cap(b"P010")))
        self.assertFalse(highlights.high_depth(Cap(b"I420")))
        yuv = np.array([715, 800, 880, 951, 512, 512], "<u2")
        bgr = highlights.render(yuv.tobytes(), 2, 2)
        self.assertEqual(bgr.shape, (2, 2, 3))
        self.assertTrue(np.all(np.diff(bgr[:, :, 0].astype(float).ravel()) > 0))
        np.testing.assert_array_equal(bgr[:, :, 1], bgr[:, :, 2])
        with patch("highlights.shutil.which", return_value=None):
            reader = highlights.HighlightReader("video.mov", 640, 479, None)
            self.assertIsNone(reader.read())
            reader.close()

    def test_preview_needs_matching_frames(self):
        video = Video.__new__(Video)
        video.frames = [b"x" + bytes([i]) for i in range(50)]
        video.n = len(video.frames)
        hint = dict(
            fingerprint=video.fingerprint(),
            frames=video.n,
            closeup=True,
            turn=0,
            proposals=[[4, 41]],
        )
        self.assertTrue(video.can_preview(hint))
        self.assertFalse(video.can_preview(dict(hint, proposals=[[4, 50]])))
        self.assertFalse(video.can_preview(dict(hint, turn=8)))
        video.frames[-1] = b"changed"
        self.assertFalse(video.can_preview(hint))

    def test_native_grid_is_unchanged(self):
        frame = np.full((65, 120, 3), 238, dtype=np.uint8)
        frame[5:51, 14:38] = [27, 16, 124]
        ok, encoded = cv.imencode(".jpg", frame)
        self.assertTrue(ok)
        video = Video.__new__(Video)
        video.frames = [encoded.tobytes()] * 5
        video.n = len(video.frames)
        original = video.decode(0)
        fingerprints = set()
        for turn in range(4):
            video.proxy_turn = turn
            fingerprints.add(video.fingerprint())
            np.testing.assert_array_equal(video.decode(0), np.rot90(original, -turn))
            np.testing.assert_array_equal(video.decode(0, -turn), original)
            self.assertEqual(video.frame(0, -turn), video.frames[0])
            display = cv.imdecode(np.frombuffer(video.frame(0), np.uint8), cv.IMREAD_COLOR)
            self.assertEqual(display.shape, video.decode(0).shape)
        self.assertEqual(len(fingerprints), 4)

    def test_rotations(self):
        h, w = 480, 640
        points = np.array([[0, 0], [w - 1, h - 1], [234.5, 372.8]])
        for r in range(4):
            p = closeup.screen(points, w, h, r)
            W, H = (h, w) if r % 2 else (w, h)
            self.assertTrue((p >= 0).all() and (p < [W, H]).all())
            np.testing.assert_allclose(closeup.screen(p, W, H, -r), points)

    def test_reject_blank_or_cancel(self):
        class Blank:
            n = 38
            w = 960
            h = 540

            def decode(self, idx, turns=0):
                return np.full((self.h, self.w, 3), 229, np.uint8)

        self.assertIsNone(closeup.scan(Blank()))
        flag = threading.Event()
        flag.set()
        with self.assertRaises(InterruptedError):
            closeup.scan(Blank(), cancel=flag)

    def test_track_through_an_outlier(self):
        n = 21
        h = np.zeros((n, 2, 5))
        h[:, :, 2:4] = [np.pi / 2, 60.0]
        h[:, 0, 0] = np.linspace(330, 450, n)
        h[:, 0, 1] = 181
        h[:, 0, 4] = 108
        h[:, 1, :2] = [978, 505]
        h[:, 1, 4] = 92
        h[10, 1, 4] = 114
        t = np.zeros((n, 1, 5))
        t[:, :, 4] = 100
        path = button.sequence(h, t)
        np.testing.assert_allclose(path[:, :2], h[:, 0, :2])

    def test_tip_projection(self):
        ctr = np.array([620, 365])
        pose = np.array([[626, 210, 1.2, 67, 0.037, 0.0], [626, 210, 1.2, 67, 0.037, -0.38]])
        origin, z = cylinder.tips(pose, ctr, 1010.0, 0)
        np.testing.assert_allclose(origin, pose[:, :2])
        tip, zt = cylinder.tips(pose, ctr, 1010.0)
        np.testing.assert_allclose(tip[1], tip[0])
        self.assertTrue(np.all(zt > z))
        self.assertGreater(tip[0, 1], 2 * ctr[1])


class Tracking(unittest.TestCase):
    def test_camera_versus_pen(self):
        rng = np.random.default_rng(56)
        ref = rng.uniform([0, 0], [1180, 700], (90, 2))
        obs = ref + [6.1, -3.7]
        obs[2::5] += rng.uniform(16, 81, obs[2::5].shape)
        T, H, reliable = camera.fit(ref, obs, center=[590.0, 350.0])
        self.assertGreater(reliable, 55)
        for model in T, H:
            np.testing.assert_allclose(model[:2, 2], [6.1, -3.7], atol=0.01)
        self.assertEqual(camera.fit(ref[:2], obs[:2])[2], 0)
        # Real changes of writing position along with a pan and an abrupt
        # whole-frame shift. Only writing-position changes should split.
        n = 98
        centers = np.c_[np.full(n, 430.0), 158 + np.sin(np.arange(n) * 0.24) * 18]
        centers[30:, 0] += 110
        centers[65:, 0] += 100
        centers[:, 0] += np.arange(n) * 3
        centers[50:, 0] += 75
        steps = np.repeat(np.eye(3)[None], n - 1, axis=0)
        steps[:, 0, 2] = 3
        steps[49, 0, 2] += 75
        data = closeup.Observations(centers, None, np.stack([steps, steps], 1), None, None)
        self.assertEqual(data.proposals(30.0), [[0, 29], [30, 64], [65, 97]])

    def test_roundtrip_strokes(self):
        xy = np.vstack(
            [
                np.repeat([[4, 30]], 3, 0),
                np.linspace([4, 30], [70, 30], 8),
                np.linspace([70, 30], [33, 3], 6),
                np.linspace([33, 3], [33, 62], 10),
                np.repeat([[33, 62]], 4, 0),
            ]
        )
        n = len(xy)
        req = dict(
            time=np.arange(n) / 30.0,
            quality=np.ones(n),
            depth=np.full(n, 0.7),
            audio=np.zeros(n),
            motion=np.zeros(n),
            xy=xy,
            hasSound=False,
            mode="barrel",
            profile="closeup",
        )
        spans = penlifts.split(xy, req)
        self.assertEqual(spans, [[2, 11], [17, 27]])
        self.assertEqual(edit_payload(json.loads(encode(req))), spans)
        for method in ("detailed", "limited"):
            c = rank(dict(xy=xy, bounds=spans, model=method))
            self.assertEqual(c["candidates"][0]["char"], "十")
        self.assertEqual(penlifts.split(xy * 0, req), [])

    def test_intervals_stay_in_range(self):
        rng = np.random.default_rng(1535)
        for fps in (12, 23.976, 29.97, 30, 60, 120, 240):
            for n in (3, 5, 17, 43, 140):
                x = np.cumsum(rng.normal(size=(n, 2)) * 8, 0)
                z = dict(time=np.arange(n) / fps, quality=np.ones(n), depth=rng.random(n))
                prev = 0.0
                for a, b in penlifts.split(x, z):
                    self.assertTrue(prev <= a < b <= n - 1)
                    prev = b


class Ranking(unittest.TestCase):
    def test_directed_matching(self):
        bank = get_bank()
        for mode in ("detailed", "limited"):
            for ch in "水林日高":
                samples = np.array(bank.template(ch), float) * 0.8 + [110, 47]
                rows = bank.rank(samples.tolist(), model=mode)
                self.assertEqual(rows[0]["char"], ch)
                self.assertGreater(rows[0]["score"], rows[1]["score"])

    def test_optional_association(self):
        bank = get_bank()
        for line in ["春眠不觉晓", "长风破浪会有时"]:
            data = [bank.template(c) for c in line]
            before = encode(data)
            self.assertEqual(poetry.suggest(data)["line"], line)
            self.assertEqual(before, encode(data))
            self.assertIsNone(poetry.suggest(data[::-1]))
            self.assertIsNone(poetry.suggest(data, ["龘"] + [""] * (len(data) - 1)))
            self.assertIsNone(poetry.suggest(data[:-1] + [[]]))
        self.assertIsNone(poetry.suggest([bank.template(c) for c in "春夏秋冬星辰雨"]))
        self.assertIsNone(poetry.suggest([bank.template(c) for c in "花草树木"]))


if __name__ == "__main__":
    unittest.main()
