"""Conservative, frame-level consensus for the CCT-S v2 global plate head."""

from collections import defaultdict
import numpy as np

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
MIN_CHAR, MIN_MEAN = 0.85, 0.95
MIN_FRAMES, MIN_SHARE = 3, 0.75


def blank(status, frames=0, votes=0):
    return dict(
        ocr_text="", ocr_score=None, ocr_votes=votes, ocr_frames=frames, ocr_status=status
    )


def decode(p):
    return "".join(ALPHABET[i] for i in p.argmax(1)).rstrip("_")


def consensus(frame_ids, probabilities):
    """Two views per frame. Ambiguous or weak votes stay in the denominator."""
    n = len(set(frame_ids))
    if not n:
        return blank("Too few frames")
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.shape != (2 * len(frame_ids), 10, len(ALPHABET))
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1.00001
        or not np.allclose(p.sum(-1), 1, atol=1e-4)
    ):
        return blank("Unavailable", n)
    seen = set()
    votes = defaultdict(list)
    for frame, a, b in zip(frame_ids, p[::2], p[1::2]):
        if frame in seen:
            continue
        seen.add(frame)
        word = decode(a)
        if word != decode(b) or "_" in word or len(word) < 4:
            continue
        confidence = ((a + b) / 2).max(axis=1)
        # Check the first end marker too, but never boost a score with padding.
        score = float(confidence[: len(word)].mean())
        if confidence[: len(word) + 1].min() >= MIN_CHAR and score >= MIN_MEAN:
            votes[word].append(score)
    word, scores = max(votes.items(), key=lambda pair: len(pair[1]), default=("", []))
    if n < MIN_FRAMES:
        return blank("Too few frames", n, len(scores))
    if len(scores) < MIN_FRAMES or len(scores) / n < MIN_SHARE:
        return blank("Uncertain", n, len(scores))
    return dict(
        ocr_text=word,
        ocr_score=round(float(np.mean(scores)), 6),
        ocr_votes=len(scores),
        ocr_frames=n,
        ocr_status="Read",
    )


def evidence(row):
    if row.get("ocr_text"):
        s = float(row["ocr_score"])
        confidence = ">99%" if s > 0.99 else f"{s:.0%}"
        return f"{confidence}   {row['ocr_votes']}/{row['ocr_frames']} frames"
    if row.get("ocr_status") in ("Uncertain", "Too few frames"):
        return f"{row['ocr_votes']}/{row['ocr_frames']} frames"
    return ""


def caption(row):
    return (row.get("ocr_text") or row.get("ocr_status") or "Not run") + (
        "   " + evidence(row) if evidence(row) else ""
    )
