"""End-to-end checks with procedural images only. No user files required."""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import VERSION
from compare import compare
from demo import make_demo
from pipeline import analyze, automatic, edit_payload, encode, get_bank, project
from server import LocalServer, check_container, rank
from strokes import path_for, trimmed_strokes


class Geometry(unittest.TestCase):
    def test_bank(self):
        self.assertEqual(len(get_bank().names), 9574)
        self.assertEqual(get_bank().rank([]), [])
        with self.assertRaises(ValueError):
            get_bank().rank([[[float("nan"), 0], [1.0, 2.0]]])
        with self.assertRaises(ValueError):
            get_bank().rank([[[1.0, 2.0], [3.0, 4.0]]] * 41)
        with self.assertRaises(ValueError):
            rank(dict(xy=[[0, 0], [1, 0], [1, 1]], bounds=[[0, 2], [1, 2]]))

    def test_occluded_tip(self):
        v, c, p, contact = make_demo()
        # The pen tip is left of the recorded pixels throughout.
        self.assertLess(float(p[:, 3, 0].max()), 0)
        item = analyze(v, c)
        actual = path_for(item)
        reference = p[:, 3] - p[:, 2]
        d = actual - reference
        d -= np.median(d, axis=0)
        self.assertLess(float(np.sqrt((d * d).sum(1).mean())), 4.0)
        self.assertEqual(item["bounds"], contact)
        self.assertEqual(item["candidates"][0]["char"], "水")
        r = json.loads(encode(project(v, [item])))
        self.assertNotIn("path", r["video"])
        self.assertNotIn("framesData", r["video"])
        self.assertEqual(r["format"], "inktrace-1")
        payload = {k: item[k] for k in ("time", "quality", "depth", "audio", "motion", "hasSound")}
        payload["xy"] = actual
        payload["mode"] = c["mode"]
        self.assertEqual(edit_payload(payload), contact)
        self.assertEqual(rank(dict(xy=actual, bounds=contact))["candidates"][0]["char"], "水")
        result = compare(dict(xy=actual, bounds=contact))
        self.assertEqual(len(result["trials"]), 8)
        self.assertEqual(result["votes"][0][0], "水")

    def test_manual_visible(self):
        v, c, p, bounds = make_demo("十", floating=False, shake=True, audio=False)
        it = analyze(v, c)
        self.assertEqual(it["candidates"][0]["char"], "十")
        self.assertFalse(it["hasSound"])
        self.assertEqual(it["gain"], 0)
        t = threading.Event()
        t.set()
        with self.assertRaises(InterruptedError):
            analyze(v, c, cancel=t)
        with self.assertRaises(ValueError):
            analyze(v, {**c, "end": 1})
        with self.assertRaises(ValueError):
            analyze(v, {**c, "points": [[-10, 55]]})

    def test_auto_red_blue(self):
        for label, fps in [("人", 24), ("中", 48), ("山", 60)]:
            with self.subTest(letter=label, fps=fps):
                v, c, p, b = make_demo(label, True, True, False, fps)
                res = automatic(v, turn=0, mode="color", gain=2.0)
                self.assertEqual(res["errors"], [])
                self.assertEqual(res["items"][0]["candidates"][0]["char"], label)

    def test_interp(self):
        x = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        np.testing.assert_allclose(
            trimmed_strokes(x, [[0.5, 2.5]], 0)[0], [[0.5, 1.0], [1.0, 2.0], [2.0, 3.0], [2.5, 3.5]]
        )
        with self.assertRaises(ValueError):
            check_container(b"plain text")
        check_container(b"\x00\x00\x00\x20ftypisom")


class LocalUI(unittest.TestCase):
    def test_local_server(self):
        with LocalServer() as server:
            loop = threading.Thread(target=server.run, daemon=True)
            loop.start()

            def get(path, body=None, headers=None):
                req = urllib.request.Request(server.url + path, body, headers=headers or {})
                try:
                    with urllib.request.urlopen(req, timeout=10) as res:
                        return res.read()
                except urllib.error.HTTPError as ex:
                    ex.close()
                    raise

            try:
                self.assertIn("拾笔".encode("utf-8"), get(""))
                self.assertEqual(json.loads(get("state"))["version"], VERSION)
                self.assertIn("文鼎".encode("utf-8"), get("license"))
                self.assertIn(b"Hanzi", get("licenses"))
                self.assertIn("双点".encode("utf-8"), get("guide.html"))
                with self.assertRaises(urllib.error.HTTPError) as e:
                    get("demo", b"{}")
                self.assertEqual(e.exception.code, 403)
                with self.assertRaises(urllib.error.HTTPError):
                    get("state", headers={"Origin": "https://other.invalid"})
                with self.assertRaises(urllib.error.HTTPError):
                    get("../app.py")
                with self.assertRaises(urllib.error.HTTPError):
                    get("open", b"not a movie", {"X-InkTrace": "1", "X-File-Name": "x.txt"})
                r = json.loads(get("demo", b"{}", {"X-InkTrace": "1"}))
                end = time.monotonic() + 20
                while time.monotonic() < end:
                    state = json.loads(get("status"))
                    if not state["busy"]:
                        break
                    time.sleep(0.05)
                self.assertFalse(state["busy"])
                self.assertEqual(state["error"], "")
                result = json.loads(get("result?job=" + str(r["job"])))
                self.assertEqual(result["items"][0]["candidates"][0]["char"], "水")
                self.assertTrue(
                    get("frame?id=15&epoch=" + str(state["epoch"])).startswith(b"\xff\xd8")
                )
            finally:
                get("close", b"{}", {"X-InkTrace": "1"})
                loop.join(5)
                self.assertFalse(loop.is_alive())


if __name__ == "__main__":
    unittest.main(verbosity=2)
