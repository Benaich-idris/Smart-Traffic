"""Conservative cross-track review and image checks. Never merge vehicle counts."""

from collections import defaultdict
import bisect
import cv2
import numpy as np


def paint_like(image, sample):
    """Flag weak detections that blend into saturated bodywork on all sides."""
    if sample["confidence"] >= 0.72:
        return False
    x, y, r, b = sample["box"]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    core = hsv[y:b, x:r]
    hue, sat, val = np.median(core.reshape(-1, 3), axis=0)
    if sat < 125:
        return False
    strips = (hsv[:y, x:r], hsv[b:, x:r], hsv[y:b, :x], hsv[y:b, r:])
    similar = 0
    for strip in strips:
        if strip.size:
            h, s, v = np.median(strip.reshape(-1, 3), axis=0)
            diff = abs(hue - h)
            similar += int(min(diff, 180 - diff) < 9 and s > 105 and abs(v - val) < 60)
    return similar >= 3


def overlap(a, b):
    l, t, r, d = a
    x, y, w, h = b
    inter = max(0, min(w, r) - max(x, l)) * max(0, min(h, d) - max(y, t))
    return inter / max(1, (r - l) * (d - t) + (w - x) * (h - y) - inter)


def links(data, counts, pools):
    """Propose a crop for manual review only when a single nearby fragment fits."""
    paths = defaultdict(dict)
    for i, tracks in enumerate(data["frames"]):
        for tid, cls, *box in tracks:
            paths[tid][i] = (cls, box)
    fps = data["fps"]
    sources = {}
    # Index strong, uncounted track endings by frame for long recordings.
    ends = defaultdict(list)
    for tid, samples in pools.items():
        if tid in counts or not paths[tid]:
            continue
        end = max(paths[tid])
        good = [
            s
            for s in samples
            if s["confidence"] >= 0.55
            and 0 <= end - s["frame"] <= fps * 0.45
            and s["frame"] in paths[tid]
        ]
        if len(good) >= 2:
            ends[end].append(tid)
            sources[tid] = good
    options = defaultdict(list)
    users = defaultdict(set)
    for tid, event in counts.items():
        if not paths[tid]:
            continue
        first = min(paths[tid])
        last = event["frame_number"] - 1
        if last - first > fps * 1.65:
            continue
        for end in range(first - round(fps * 0.18), min(first + round(fps * 0.24), last) + 1):
            for other in ends.get(end, []):
                matches = []
                for s in sources[other]:
                    j = s["frame"]
                    cls, box = paths[other][j]
                    for k in range(max(first, j), min(last, j + round(fps * 0.30)) + 1):
                        if k not in paths[tid]:
                            continue
                        c, b = paths[tid][k]
                        if c == cls and overlap(box, b) >= 0.61:
                            matches.append(s)
                            break
                if len(matches) >= 2:
                    options[tid].append((other, matches))
                    users[other].add(tid)
    return {
        tid: items[0]
        for tid, items in options.items()
        if len(items) == 1 and len(users[items[0][0]]) == 1 and not pools.get(tid)
    }


def timing_checks(data, speeds, counts):
    """Preserve gate times but withhold speeds if geometry or sampling is poor."""
    w, h = data["size"]
    targets = defaultdict(list)
    for tid, s in speeds.items():
        if tid not in counts:
            continue
        if s["travel_seconds"] * data["fps"] < 3.99:
            s["speed_note"] = "Too few frames between gates"
        for key in ("entry_seconds", "exit_seconds"):
            i = bisect.bisect_left(data["times"], s[key])
            targets[min(i, len(data["frames"]) - 1)].append(tid)
    for i, ids in targets.items():
        for tid in ids:
            boxes = {
                k: tr
                for k in range(max(0, i - 1), min(len(data["frames"]), i + 2))
                for tr in data["frames"][k]
                if tr[0] == tid
            }
            if not boxes:
                speeds[tid]["speed_note"] = "Missing track at a gate"
                continue
            j = min(boxes, key=lambda k: abs(k - i))
            _, _, x, y, r, b = boxes[j]
            if x <= 2 or r >= w - 2 or b >= h - 2:
                speeds[tid]["speed_note"] = "Vehicle clipped at a gate"
    for tid, s in speeds.items():
        if s.get("speed_note"):
            s["speed_kmh"] = None
        if tid in counts and s["direction"] != counts[tid]["direction"]:
            s["speed_note"] = "Direction differs from crossing"
            s["speed_kmh"] = None
        s.pop("direction", None)
