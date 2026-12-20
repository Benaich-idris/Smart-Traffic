"""No pretrained weights or GPU required."""

import unittest
import numpy as np
from smart_traffic import ocr as o


def pair(word):
    idx = [o.ALPHABET.index(c) for c in word.ljust(10, "_")]
    a = np.eye(37)[idx]
    return np.stack([a, a])


def batch(*words):
    return np.concatenate([pair(w) for w in words])


A, B = "AB1234", "AB1235"


class OCRTests(unittest.TestCase):
    def test_count_once_and_accept_boundary(self):
        r = o.consensus([1, 2, 3, 4], batch(A, A, B, A))
        self.assertEqual((r["ocr_text"], r["ocr_votes"], r["ocr_frames"]), (A, 3, 4))
        self.assertEqual(o.evidence(r), ">99%   3/4 frames")

    def test_same_frame_repeated(self):
        r = o.consensus([1, 1, 2, 2], batch(A, A, A, A))
        self.assertEqual(r["ocr_status"], "Too few frames")
        self.assertFalse(r["ocr_text"])

    def test_no_result_on_split(self):
        r = o.consensus(range(5), batch(A, B, A, B, A))
        self.assertEqual((r["ocr_status"], r["ocr_votes"]), ("Uncertain", 3))
        self.assertFalse(r["ocr_text"])
        self.assertNotIn(A, o.caption(r))

    def test_weak_character(self):
        p = batch(A, A, A)
        p[:, 0, :] = 0
        p[:, 0, :2] = [0.8, 0.2]
        self.assertFalse(o.consensus(range(3), p)["ocr_text"])

    def test_weak_average(self):
        p = batch(A, A, A) * 0.90
        p[:, :, 0] += 0.10
        self.assertFalse(o.consensus(range(3), p)["ocr_text"])

    def test_views_disagree(self):
        p = batch(A, A, A)
        p[1] = pair(B)[0]
        r = o.consensus(range(3), p)
        self.assertFalse(r["ocr_text"])
        self.assertEqual(r["ocr_votes"], 2)

    def test_invalid(self):
        p = batch(A, A, A)
        p[1, 2, 1] = np.nan
        for data in [p, np.ones((5, 10, 37)), np.zeros_like(p)]:
            self.assertEqual(o.consensus(range(3), data)["ocr_status"], "Unavailable")

    def test_padding_and_length(self):
        for word in ("A12", "A_BC123", ""):
            self.assertFalse(o.consensus(range(3), batch(*[word] * 3))["ocr_text"])
        self.assertEqual(
            o.consensus(range(3), batch(*["A123456789"] * 3))["ocr_text"], "A123456789"
        )

    def test_legacy_and_review(self):
        self.assertEqual(o.caption({}), "Not run")
        self.assertEqual(o.caption(o.blank("Review link")), "Review link")
