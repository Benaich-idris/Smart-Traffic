"""Tracking, image review and export for Smart Traffic. Launched by the desktop app."""

from __future__ import annotations

import argparse
from smart_traffic import ocr as plate_ocr
import time
from smart_traffic.review import links, paint_like, timing_checks
from smart_traffic.runtime import Meter, prefetched, scan_due
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
# Fractional x,y coordinates, ordered from left to right. Separate from speed.
COUNT_LINE = [[0.04, 0.73], [0.96, 0.63]]
START_LINE = [[0.04, 0.59], [0.96, 0.55]]

WEIGHTS = ROOT / "models" / "cct_s_v2_global.onnx"
MODEL_URL = (
    "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/" + WEIGHTS.name
)
MODEL_HASH = "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b"
# Order from cct_s_v2_global_plate_config.yaml in the same release.
REGIONS = [
    "Albania",
    "Andorra",
    "Argentina",
    "Armenia",
    "Australia",
    "Austria",
    "Azerbaijan",
    "Bahrain",
    "Belarus",
    "Belgium",
    "Bosnia and Herzegovina",
    "Brazil",
    "Bulgaria",
    "Cambodia",
    "Canada",
    "Croatia",
    "Cyprus",
    "Czech Republic",
    "Denmark",
    "Estonia",
    "Finland",
    "France",
    "Georgia",
    "Germany",
    "Gibraltar",
    "Greece",
    "Guernsey",
    "Hungary",
    "Iceland",
    "Indonesia",
    "Ireland",
    "Israel",
    "Italy",
    "Latvia",
    "Liechtenstein",
    "Lithuania",
    "Luxembourg",
    "Malaysia",
    "Malta",
    "Mexico",
    "Moldova",
    "Monaco",
    "Montenegro",
    "Netherlands",
    "New Zealand",
    "North Macedonia",
    "Norway",
    "Poland",
    "Portugal",
    "Qatar",
    "Romania",
    "San Marino",
    "Serbia",
    "Singapore",
    "Slovakia",
    "Slovenia",
    "Spain",
    "Sweden",
    "Switzerland",
    "Thailand",
    "Turkey",
    "United States",
    "Ukraine",
    "United Kingdom",
    "Vietnam",
    "Unknown",
]
THRESHOLD = 0.80


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"Cannot save {path}")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    return cap


def quality(crop, confidence):
    """Compare edge energy at a common scale and favour larger native plates."""
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    center = gray[h // 5 : h - h // 5, w // 8 : w - w // 8]
    g = cv2.resize(
        center, (160, 36), interpolation=cv2.INTER_AREA if w > 210 else cv2.INTER_LINEAR
    )
    g = cv2.GaussianBlur(g, (3, 3), 0.6)
    sharpness = float(cv2.Laplacian(g, cv2.CV_32F).var())
    score = math.log1p(sharpness) * min(1, w / 210) ** 0.52 * (0.6 + 0.4 * confidence)
    return round(score, 4)


def keep_best(bank, item, spacing):
    # One entry per short time neighbourhood. Never count variants as different frames.
    close = [s for s in bank if abs(s["frame"] - item["frame"]) < spacing]
    if any(s["quality"] >= item["quality"] for s in close):
        return
    bank[:] = [s for s in bank if abs(s["frame"] - item["frame"]) >= spacing]
    bank.append(item)
    bank.sort(key=lambda s: -s["quality"])
    del bank[5:]


def associate(tracks, detections, frame, idx, bank, spacing):
    """Unique plate/track assignments, accounting for nested and overlapping boxes."""
    h, w = frame.shape[:2]
    pairs = []
    for j, (x, y, r, b, conf) in enumerate(detections):
        pw, ph = r - x, b - y
        if pw < 42 or ph < 11 or not 1.3 < pw / ph < 7.8:
            continue
        cx, cy = (x + r) / 2, (y + b) / 2
        for tid, cls, left, top, right, bottom in tracks:
            vw, vh = right - left, bottom - top
            if vw <= 0 or vh <= 0:
                continue
            u, v = (cx - left) / vw, (cy - top) / vh
            inter = max(0, min(r, right) - max(x, left)) * max(0, min(b, bottom) - max(y, top))
            if inter < 0.85 * pw * ph or not (0.03 < u < 0.97 and 0.25 < v <= 1):
                continue
            if not 0.048 <= pw / vw <= (0.8 if cls == 3 else 0.54):
                continue
            cost = (
                abs(u - 0.5)
                + 0.72 * abs(v - 0.79)
                + 0.16 * abs(math.log(pw / vw / 0.2))
                - 0.35 * conf
            )
            pairs.append((cost, tid, j))
    used, taken = set(), set()
    for _, tid, j in sorted(pairs):
        if tid in used or j in taken:
            continue
        used.add(tid)
        taken.add(j)
        x, y, r, b, conf = detections[j]
        if x <= 2 or r >= w - 2 or y <= 2 or b >= h - 2:
            continue
        dx, dy = round((r - x) * 0.065), round((b - y) * 0.20)
        l, t = max(0, x - dx), max(0, y - dy)
        crop = frame[t : min(h, b + dy), l : min(w, r + dx)].copy()
        keep_best(
            bank[tid],
            {
                "frame": idx,
                "quality": quality(frame[y:b, x:r], conf),
                "confidence": round(conf, 4),
                "box": [x - l, y - t, r - l, b - t],
                "crop": crop,
            },
            spacing,
        )


def detect(video, out, key, args, meter):
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        meter.use_gpu(torch.cuda.get_device_name(0))
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    plate_path = ROOT / "models" / "plate_detector.pt"
    if not plate_path.is_file():
        raise FileNotFoundError(f"Copy your existing plate detector to {plate_path}")
    yolo = ROOT / "yolo11n.pt"
    vehicles = YOLO(str(yolo) if yolo.exists() else "yolo11n.pt")
    plates = YOLO(str(plate_path))
    tracker = ROOT / "bytetrack_custom.yaml"
    tracker = str(tracker) if tracker.is_file() else "bytetrack.yaml"
    print(f"Tracking every frame on {device} with {tracker}", flush=True)
    meter.end()
    meter.begin("Tracking")
    scans = 0
    vehicle_seconds = plate_seconds = wait_seconds = 0.0
    cap = open_video(video)
    bank, frames, times = defaultdict(list), [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video needs valid timing information.")
        with prefetched(cap) as source:
            tick = time.perf_counter()
            for timestamp, frame in source:
                wait_seconds += time.perf_counter() - tick
                i = len(frames)
                times.append(timestamp)
                t0 = time.perf_counter()
                h, w = frame.shape[:2]
                result = vehicles.track(
                    frame,
                    classes=list(CLASSES),
                    persist=True,
                    tracker=tracker,
                    conf=0.15,
                    imgsz=960,
                    device=device,
                    verbose=False,
                )[0]
                tracks = []
                if result.boxes is not None and result.boxes.id is not None:
                    for x, y, r, b, tid, conf, cls in result.boxes.data.cpu().tolist():
                        tracks.append(
                            [int(tid), int(cls), round(x), round(y), round(r), round(b)]
                        )
                frames.append(tracks)
                vehicle_seconds += time.perf_counter() - t0
                t0 = time.perf_counter()
                eligible = [
                    tr for tr in tracks if tr[4] - tr[2] >= 135 and tr[5] - tr[3] >= 65
                ]
                if scan_due(i, eligible, w, h, COUNT_LINE, args.stride):
                    scans += 1
                    # Single detector pass over a native-resolution band containing all eligible vehicles.
                    top = max(0, min(tr[3] for tr in eligible) - 10)
                    bottom = min(h, max(tr[5] for tr in eligible) + 10)
                    boxes = plates.predict(
                        frame[top:bottom],
                        conf=0.22,
                        imgsz=960,
                        device=device,
                        verbose=False,
                    )[0].boxes
                    dets = [
                        [round(x), round(y) + top, round(r), round(b) + top, c]
                        for x, y, r, b, c, _ in boxes.data.cpu().tolist()
                    ]
                    associate(eligible, dets, frame, i, bank, max(1, round(fps * 0.10)))
                plate_seconds += time.perf_counter() - t0
                meter.update(i + 1, total)
                tick = time.perf_counter()
    finally:
        cap.release()
    meter.end()
    meter.update(len(frames), len(frames))
    if not frames or (total > 0 and len(frames) < total):
        raise ValueError(
            f"Video read stopped after {len(frames)} of {total} frames. Check your source."
        )
    valid = all(math.isfinite(x) for x in times) and all(
        b > a for a, b in itertools.pairwise(times)
    )
    if valid:
        times = [x - times[0] for x in times]
    else:
        print(
            "No monotonic timestamps. Using frame index / FPS (constant-rate video required)."
        )
        times = [i / fps for i in range(len(frames))]
    for tid, samples in bank.items():
        for s in samples:
            s["file"] = f"candidates/{tid:04d}_{s['frame']:06d}.png"
            save(out / s["file"], s.pop("crop"))
    data = {
        "scanner": {"version": "6.1-final", "line": COUNT_LINE, "stride": args.stride},
        "scan_metrics": {
            "plate_passes": scans,
            "vehicle_s": round(vehicle_seconds, 3),
            "plate_s": round(plate_seconds, 3),
            "decode_wait_s": round(wait_seconds, 3),
        },
        "key": key,
        "size": [w, h],
        "fps": fps,
        "times": times,
        "frames": frames,
        "timing": "video timestamps" if valid else "constant FPS",
        "samples": {str(k): v for k, v in bank.items()},
    }
    dump(out / "tracks.json", data)
    return data


def rectify(img, box):
    """Fit a plausible outer quadrilateral. Prefer the original over a risky warp."""
    x, y, r, b = box
    w, h = r - x, b - y
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 135)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if not 0.60 * w * h <= cv2.contourArea(c) <= 1.27 * w * h:
            continue
        q = cv2.approxPolyDP(c, 0.022 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        v = q.reshape(4, 2).astype(np.float32)
        left, right = np.split(v[v[:, 0].argsort()], 2)
        tl, bl = left[left[:, 1].argsort()]
        tr, br = right[right[:, 1].argsort()]
        if min(tl[0], bl[0]) > x + 0.095 * w or max(tr[0], br[0]) < r - 0.095 * w:
            continue
        lengths = [
            float(np.linalg.norm(a - z)) for a, z in ((tr, tl), (br, bl), (bl, tl), (br, tr))
        ]
        if (
            min(lengths[:2]) < 0.77 * w
            or min(lengths[2:]) < 0.48 * h
            or max(lengths[2:]) > 1.8 * min(lengths[2:])
        ):
            continue
        W, H = round(max(lengths[:2])), round(max(lengths[2:]))
        if not 1.25 < W / H < 8:
            continue
        mx, my = max(1, round(0.035 * W)), max(1, round(0.065 * H))
        src = np.float32([tl, tr, br, bl])
        dst = np.float32(
            [[mx, my], [W + mx - 1, my], [W + mx - 1, H + my - 1], [mx, H + my - 1]]
        )
        M = cv2.getPerspectiveTransform(src, dst)
        fixed = cv2.warpPerspective(
            img,
            M,
            (W + 2 * mx, H + 2 * my),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return fixed, "perspective"
    lines = cv2.HoughLinesP(
        cv2.Canny(gray, 50, 140),
        1,
        np.pi / 360,
        max(12, w // 5),
        minLineLength=0.4 * w,
        maxLineGap=0.09 * w,
    )
    if lines is not None:
        angles = [
            math.degrees(math.atan2(float(d - b0), float(c - a)))
            for a, b0, c, d in lines.reshape(-1, 4)
            if c - a > 0.35 * w and abs(d - b0) < 0.45 * (c - a)
        ]
        if angles:
            angle = float(np.median(angles))
            if 1.0 <= abs(angle) <= 22 and np.median(np.abs(np.array(angles) - angle)) < 4:
                center = ((x + r) / 2, (y + b) / 2)
                M = cv2.getRotationMatrix2D(center, angle, 1)
                H = max(12, round(h - 0.72 * w * abs(math.sin(math.radians(angle)))))
                W = round(w * 1.05)
                M[:, 2] += np.array([W / 2, H / 2]) - center
                return cv2.warpAffine(
                    img,
                    M,
                    (W, H),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                ), "rotation"
    return img[y:b, x:r].copy(), "original"


def enhance(img):
    w = img.shape[1]
    scale = max(1, min(4, 560 / w))
    up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.45, tileGridSize=(5, 3)).apply(lab[:, :, 0])
    up = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(up, 1.28, cv2.GaussianBlur(up, (0, 0), 1.2), -0.28, 0)


def country_session():
    import onnxruntime as ort

    if not WEIGHTS.exists():
        print("Downloading the plate text and region model once (~5 MB)...")
        WEIGHTS.parent.mkdir(exist_ok=True)
        tmp = WEIGHTS.with_suffix(".part")
        with urllib.request.urlopen(MODEL_URL, timeout=45) as response:
            tmp.write_bytes(response.read(6_000_000))
        if digest(tmp) != MODEL_HASH:
            raise ValueError("Country model download failed integrity check.")
        tmp.replace(WEIGHTS)
    if digest(WEIGHTS) != MODEL_HASH:
        raise ValueError(f"Unexpected model file at {WEIGHTS}. Check the model version.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(WEIGHTS), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def decide(vectors):
    if len(vectors) == 0:
        return "Unknown", None, 0
    mean = np.mean(vectors, axis=0)
    i = int(mean.argmax())
    support = int(np.sum(np.argmax(vectors, axis=1) == i))
    score = round(float(mean[i]), 5)
    strong = sum(int(p.argmax()) == i and p[i] >= 0.65 for p in vectors)
    if strong < 2 or support / len(vectors) < 0.70 or score < THRESHOLD:
        return "Unknown", score, support
    return REGIONS[i], score, support


def review(data, out, session, counts=None, regions=True):
    info = {}
    counts = counts or {}
    pools = {}
    rejected = []
    for key, samples in data["samples"].items():
        tid = int(key)
        valid = []
        neutral = []
        for sample in samples:
            if (
                tid in counts
                and abs(sample["frame"] + 1 - counts[tid]["frame_number"]) > 3 * data["fps"]
            ):
                continue
            img = cv2.imread(str(out / sample["file"]))
            if img is None:
                raise ValueError("Missing candidate. Reanalyze without track reuse.")
            if paint_like(img, sample):
                rejected.append(
                    {"track": tid, "file": sample["file"], "reason": "Possible body lettering"}
                )
                continue
            valid.append(sample)
            x, y, r, b = sample["box"]
            sat = cv2.cvtColor(img[y:b, x:r], cv2.COLOR_BGR2HSV)[:, :, 1]
            if np.median(sat) < 110:
                neutral.append(sample)
        if len(neutral) >= 2 and max(a["confidence"] for a in neutral) >= 0.45:
            valid = neutral
        if valid:
            pools[tid] = valid
    proposed = links(data, counts, pools)
    for tid, (source, samples) in proposed.items():
        pools[tid] = samples
    dump(
        out / "plate_checks.json",
        {
            "rejected": rejected,
            "suggestions": {
                str(t): {"source_track": source, "frames": [s["frame"] + 1 for s in values]}
                for t, (source, values) in proposed.items()
            },
        },
    )
    for key, samples in pools.items():
        usable = []
        ids = []
        for s in samples:
            img = cv2.imread(str(out / s["file"]))
            if img is None:
                raise ValueError("Missing candidate. Rerun without --reuse.")
            x, y, r, b = s["box"]
            fixed, mode = rectify(img, s["box"])
            raw = img[y:b, x:r]
            if s is samples[0]:
                name = f"vehicle_{int(key):04d}.png"
                save(out / "original" / name, img)
                save(out / "corrected" / name, fixed)
                save(out / "plates" / name, enhance(fixed))
                best_mode = mode
            if r - x >= 70 and b - y >= 15 and s["quality"] >= 0.45 * samples[0]["quality"]:
                usable.append((raw, fixed))
                ids.append(s["frame"])
        vectors = []
        ocr = plate_ocr.blank(
            "Review link"
            if key in proposed
            else "Not counted"
            if key not in counts
            else "Too few frames"
            if not usable
            else "Unavailable"
        )
        if session is not None and usable and key not in proposed:
            batch = np.stack(
                [
                    cv2.cvtColor(cv2.resize(im, (128, 64)), cv2.COLOR_BGR2RGB)
                    for pair in usable
                    for im in pair
                ]
            )
            try:
                heads = ["region"] if regions else []
                if key in counts:
                    heads.append("plate")
                if heads:
                    output = dict(zip(heads, session.run(heads, {"input": batch})))
                    if regions:
                        vectors = (
                            output["region"].reshape(len(usable), 2, len(REGIONS)).mean(axis=1)
                        )
                    if "plate" in output:
                        ocr = plate_ocr.consensus(ids, output["plate"])
            except Exception as exc:
                print(f"Plate analysis unavailable for track {key}. {exc}", flush=True)
        country, score, support = decide(vectors)
        info[int(key)] = {
            **ocr,
            "plate": "plates/" + name,
            "plate_status": "Review link" if key in proposed else "Direct",
            "plate_source_id": proposed[key][0] if key in proposed else key,
            "best_frame": samples[0]["frame"] + 1,
            "quality": samples[0]["quality"],
            "correction": best_mode,
            "country": country,
            "top_region_score": score,
            "agreeing_frames": support,
            "scored_frames": len(vectors),
        }
    return info


def gate_hit(state, tid, point, t, line, margin):
    """Confirm outside the dead band, time at zero, reject beyond either endpoint."""
    a, b = line
    v = b - a
    length = float(np.linalg.norm(v))
    x, y = point - a
    d = float(v[0] * y - v[1] * x) / length
    side = 1 if d > margin else -1 if d < -margin else 0
    prev = state.get(tid)
    confirmed = 0
    pending = None
    if prev is not None and 0 < t - prev[0] <= 0.30:
        t0, p0, d0, confirmed, pending = prev
        if confirmed and d0 * confirmed >= 0 and d * confirmed < 0:
            u = d0 / (d0 - d)
            along = float(np.dot(p0 + u * (point - p0) - a, v)) / length**2
            pending = t0 + u * (t - t0) if 0 <= along <= 1 else None
        if d * confirmed > 0:
            pending = None
    result = None
    if side:
        if side == -confirmed and pending is not None:
            result = ("DOWN" if side > 0 else "UP", pending)
        confirmed = side
        pending = None
    state[tid] = (t, point, d, confirmed, pending)
    return result


def make_lines(cal, size):
    lines = [np.array(COUNT_LINE, float) * size]
    if cal:
        if cal["metres"] is not None and (
            not math.isfinite(cal["metres"]) or cal["metres"] <= 0
        ):
            raise ValueError("Distance must be positive and finite.")
        gates = np.array(cal["gates"], float)
        if gates.shape != (2, 2, 2) or not np.all((gates >= 0) & (gates <= 1)):
            raise ValueError("Select two gate segments inside the frame.")
        for g in gates:
            if g[1, 0] - g[0, 0] < 0.05:
                raise ValueError("Draw each gate across the lane, left to right.")
        if max(gates[0, :, 0].min(), gates[1, :, 0].min()) >= min(
            gates[0, :, 0].max(), gates[1, :, 0].max()
        ):
            raise ValueError("Both gates must span the same traffic lane.")
        L = max(gates[:, 0, 0])
        R = min(gates[:, 1, 0])
        far, near = (np.interp([L, R], g[:, 0], g[:, 1]) for g in gates)
        if min(near - far) < 0.012:
            raise ValueError(
                "Choose the far gate first. Gates must stay separate across the lane."
            )
        lines.extend(gates * size)
    return lines


def analyze(data, cal):
    lines = make_lines(cal, data["size"])
    states = [{} for line in lines]
    margin = max(1.5, data["size"][1] * 0.003)
    counts, speeds, starts = {}, {}, {}
    last_seen = {}
    labels = defaultdict(Counter)
    for i, (t, tracks) in enumerate(zip(data["times"], data["frames"])):
        for tid, cls, x, y, r, b in tracks:
            if t - last_seen.get(tid, t) > 0.30:
                starts.pop(tid, None)
            last_seen[tid] = t
            labels[tid][cls] += 1
            p = np.array([(x + r) / 2, b])
            for k, line in enumerate(lines):
                hit = gate_hit(states[k], tid, p, t, line, margin)
                if hit is None:
                    continue
                direction, tc = hit
                if k == 0:
                    counts.setdefault(
                        tid,
                        {
                            "vehicle_id": tid,
                            "direction": direction,
                            "frame_number": i + 1,
                            "timestamp_seconds": round(tc, 4),
                        },
                    )
                    continue
                if tid in speeds:
                    continue
                if k == (1 if direction == "DOWN" else 2):
                    starts[tid] = (tc, direction)
                elif tid in starts:
                    ta, first = starts.pop(tid)
                    dt = tc - ta
                    if first == direction and dt >= 2 / data["fps"]:
                        speeds[tid] = {
                            "direction": direction,
                            "speed_kmh": round(3.6 * cal["metres"] / dt, 1)
                            if cal["metres"]
                            else None,
                            "speed_frame": i + 1,
                            "entry_seconds": round(ta, 4),
                            "exit_seconds": round(tc, 4),
                            "travel_seconds": round(dt, 4),
                            "distance_m": cal["metres"],
                        }
    # Reject transient edge fragments. Simultaneous vehicles keep their own IDs.
    for tid in list(counts):
        if sum(labels[tid].values()) < max(3, math.ceil(0.28 * data["fps"])):
            counts.pop(tid)
            speeds.pop(tid, None)
    for tid, e in counts.items():
        e["vehicle_class"] = CLASSES[labels[tid].most_common(1)[0][0]]
    timing_checks(data, speeds, counts)
    return counts, speeds, lines


def write_results(out, counts, speeds, info):
    cols = [
        "vehicle_id",
        "vehicle_class",
        "direction",
        "frame_number",
        "timestamp_seconds",
        "speed_kmh",
        "distance_m",
        "entry_seconds",
        "exit_seconds",
        "travel_seconds",
        "speed_frame",
        "country",
        "top_region_score",
        "agreeing_frames",
        "scored_frames",
        "plate",
        "best_frame",
        "quality",
        "correction",
        "plate_status",
        "plate_source_id",
        "ocr_text",
        "ocr_score",
        "ocr_votes",
        "ocr_frames",
        "ocr_status",
    ]
    with (out / "vehicle_counts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols + ["speed_mode", "speed_note"])
        writer.writeheader()
        for tid, event in counts.items():
            writer.writerow(
                {
                    **event,
                    **speeds.get(tid, {}),
                    **info.get(tid, {"country": "Unknown", **plate_ocr.blank("No image")}),
                }
            )
    with (out / "plate_review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["vehicle_id"] + cols[11:])
        writer.writeheader()
        for tid, item in info.items():
            writer.writerow(dict(vehicle_id=tid, **item))


def panel(out, events, info, speeds, cal, i, wide):
    """Build the static part of the display only when counts or speed change."""
    from functools import lru_cache

    from PIL import Image, ImageDraw, ImageFont

    bg = "#0b141d"
    card = "#14232f"
    fg = "#f4f8fa"
    soft = "#a6bbcb"
    mint = "#64e2c1"
    amber = "#ffd169"
    page = Image.new("RGB", (1280, 720), bg)
    draw = ImageDraw.Draw(page)

    @lru_cache(None)
    def font(size, bold):
        for base in (
            ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf")
            if bold
            else ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf")
        ):
            try:
                return ImageFont.truetype(base, size)
            except OSError:
                pass
        return ImageFont.load_default()

    def txt(x, y, value, size=17, color=fg, bold=False, limit=1000):
        value = str(value)
        while size > 10 and draw.textlength(value, font=font(size, bold)) > limit:
            size -= 1
        draw.text((x, y), value, font=font(size, bold), fill=color, anchor="lm")

    def tile(x, y, w, h, fill=card):
        draw.rounded_rectangle((x, y, x + w, y + h), radius=13, fill=fill)

    def thumb(record, x, y, w, h):
        tile(x, y, w, h, "#081119")
        if record.get("plate"):
            with Image.open(out / record["plate"]) as im:
                a = min((w - 12) / im.width, (h - 10) / im.height)
                pic = im.resize(
                    (round(im.width * a), round(im.height * a)),
                    Image.Resampling.LANCZOS,
                )
                page.paste(pic, (x + (w - pic.width) // 2, y + (h - pic.height) // 2))
        else:
            txt(x + 12, y + h // 2, "No plate", 15, soft, limit=w - 20)

    def car(tid, x, y, w, h):
        path = out / "vehicles" / f"vehicle_{tid:04d}.jpg"
        if path.exists():
            thumb({"plate": str(path.resolve())}, x, y, w, h)

    def velocity(tid):
        s = speeds.get(tid)
        if s and s["speed_frame"] <= i:
            if s.get("speed_note") and cal["metres"]:
                return "Review gates"
            if s["speed_kmh"] is None:
                return f"{s['travel_seconds']:.2f} s"
            return f"{s['speed_kmh']:.1f} km/h"
        return "—"

    def guess(row):
        if row.get("plate_status") == "Review link":
            return "Review link"
        if row.get("country", "Unknown") == "Unknown":
            return "Unknown"
        score = row["top_region_score"]
        text = ">99%" if score > 0.99 else f"{score:.0%}"
        return f"{row['country']}   {text}"

    start = 818 if wide else 434
    width = 1250 - start
    txt(start, 42, "Smart Traffic", 29, fg, True)
    txt(start, 78, "RECORDED VIDEO    /    CROSSING REVIEW", 13, mint, True, limit=width)
    a, b = (24, 503) if wide else (start, 112)
    length = 758 if wide else width
    down = sum(e["direction"] == "DOWN" for e in events)
    span = (length - 24) // 3
    for n, (title, val, color) in enumerate(
        [
            ("Total", len(events), fg),
            ("Down", down, mint),
            ("Up", len(events) - down, amber),
        ]
    ):
        x = a + n * (span + 12)
        tile(x, b, span, 86)
        txt(x + 18, b + 43, title, 18, soft)
        txt(x + span - 86, b + 43, str(val), 34, color, True, limit=78)
    y = 109 if wide else 218
    tile(start, y, width, 226)
    x = start + 18
    txt(x, y + 26, "LATEST CROSSING", 13, mint, True)
    if events:
        e = events[-1]
        tid = e["vehicle_id"]
        record = info.get(tid, {})
        txt(
            x,
            y + 57,
            f"{e['vehicle_class']}  #{tid:04d}     /     {e['direction']}     /     {e['timestamp_seconds']:.2f} s",
            18,
            fg,
            True,
            width - 30,
        )
        cw = 0 if wide else 180
        if cw:
            car(tid, x, y + 80, cw - 10, 120)
        tw = int(width * 0.52) if wide else 340
        thumb(record, x + cw, y + 75, tw, 102)
        txt(
            x + cw,
            y + 201,
            "OCR   " + plate_ocr.caption(record or plate_ocr.blank("No image")),
            14,
            mint,
            True,
            tw,
        )
        xx = x + cw + tw + 18
        room = start + width - xx - 8
        txt(xx, y + 93, "Region / model score", 14, soft, limit=room)
        txt(xx, y + 121, guess(record), 21, fg, True, room)
        caption = (
            "Gate time"
            if not cal["metres"]
            else ("Demo speed" if cal.get("demo") else "Estimated speed")
        )
        txt(xx, y + 155, caption, 14, soft, limit=room)
        txt(xx, y + 184, velocity(tid), 23, amber, True, room)
    else:
        txt(x, y + 105, "Waiting for a crossing", 22, soft, limit=width - 32)
    y += 249
    txt(start, y, "PREVIOUS CROSSINGS", 13, soft, True)
    for n, e in enumerate(reversed(events[-4:-1])):
        row = y + 18 + n * 54
        tid = e["vehicle_id"]
        record = info.get(tid, {})
        thumb(record, start, row, 92, 44)
        txt(start + 104, row + 22, f"#{tid:04d}", 15, fg, True)
        if not wide:
            txt(start + 200, row + 22, e["vehicle_class"], 15, soft)
            txt(start + 328, row + 22, e["direction"], 14, mint)
        txt(
            start + (175 if wide else 437),
            row + 22,
            guess(record),
            15,
            fg,
            limit=width - (287 if wide else 567),
        )
        txt(start + width - 106, row + 22, velocity(tid), 15, amber, limit=106)
    if cal.get("demo"):
        status = f"DEMO    /    Assumed distance {cal['metres']:g} m    /    Speeds are illustrative"
    elif cal["metres"]:
        status = (
            f"Measured distance   /   {cal['metres']:g} m      •      Speeds are estimates"
        )
    else:
        status = "Gate times only    /    Use --calibrate to measure speed in km/h"
    txt(26 if wide else start, 642 if wide else 686, status, 15, soft, limit=720)
    if wide:
        txt(start, 562, "Region scores are model estimates.", 14, soft)
        if events:
            car(events[-1]["vehicle_id"], start, 589, 184, 108)
            txt(start + 202, 616, "Last vehicle", 16, soft)
            txt(start + 202, 651, f"#{events[-1]['vehicle_id']:04d}", 21, mint, True)
    else:
        txt(start + 612, 686, "Smart Traffic  /  v6.2", 13, soft, limit=194)
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def render(video, out, data, events, speeds, info, lines, cal, meter):
    size = np.array(data["size"])
    wide = size[0] / size[1] > 0.95
    scale = min(782 / size[0], 460 / size[1]) if wide else min(405 / size[0], 720 / size[1])
    w, h = np.rint(size * scale).astype(int).tolist()
    l, t = ((806 - w) // 2, (498 - h) // 2) if wide else ((405 - w) // 2, (720 - h) // 2)
    path = out / "dashboard.mp4"
    tmp = out / "rendering.mp4"
    cap = open_video(video)
    writer = cv2.VideoWriter(
        str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), data["fps"], (1280, 720)
    )
    photos = defaultdict(list)
    for tid, e in events.items():
        frame_id = e["frame_number"]
        for j in range(frame_id - 1, max(-1, frame_id - 1 - round(data["fps"])), -1):
            if any(
                k == tid and x > 2 and r < size[0] - 2 and b < size[1] - 2
                for k, cls, x, y, r, b in data["frames"][j]
            ):
                frame_id = j + 1
                break
        photos[frame_id].append(tid)
    history = []
    changes = defaultdict(list)
    for e in events.values():
        changes[e["frame_number"]].append(e)
    updates = {s["speed_frame"] for s in speeds.values()}
    try:
        if not writer.isOpened():
            raise OSError("MP4 video writer unavailable.")
        with prefetched(cap) as source:
            for i, tracks in enumerate(data["frames"], start=1):
                packet = next(source, None)
                if packet is None:
                    raise ValueError(f"Failed to render frame {i}.")
                _, src = packet
                if i in photos:
                    for tid, cls, x, y, r, b in tracks:
                        if tid in photos[i] and r > x and b > y:
                            crop = src[max(0, y) : b, max(0, x) : r]
                            factor = min(1, 700 / crop.shape[1], 500 / crop.shape[0])
                            save(
                                out / "vehicles" / f"vehicle_{tid:04d}.jpg",
                                cv2.resize(
                                    crop,
                                    None,
                                    fx=factor,
                                    fy=factor,
                                    interpolation=cv2.INTER_AREA,
                                ),
                            )
                if i in changes:
                    history.extend(sorted(changes[i], key=lambda e: e["timestamp_seconds"]))
                if i == 1 or i in changes or i in updates or i in photos:
                    background = panel(out, history, info, speeds, cal, i, wide)
                board = background.copy()
                pic = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
                for line, col, tag in zip(
                    lines,
                    [(67, 210, 255), (242, 214, 46), (78, 136, 255)],
                    ["PLATE", "A", "B"],
                ):
                    if tag == "B" and np.max(np.abs(line - lines[0])) * scale < 3:
                        continue
                    a, b = np.rint(line * scale).astype(int)
                    cv2.line(pic, a, b, col, 2, cv2.LINE_AA)
                    cv2.putText(
                        pic,
                        tag,
                        (min(w - 60, a[0] + 7), max(14, a[1] - 6)),
                        0,
                        0.45,
                        col,
                        1,
                        cv2.LINE_AA,
                    )
                for tid, cls, x, y, r, b in tracks:
                    x, y, r, b = np.rint(np.array([x, y, r, b]) * scale).astype(int)
                    if r - x < 16:
                        continue
                    counted = events.get(tid, {}).get("frame_number", math.inf) <= i
                    color = (195, 231, 97) if counted else (250, 250, 250)
                    label = f"#{tid}"
                    if (
                        cal["metres"]
                        and tid in speeds
                        and speeds[tid]["speed_kmh"] is not None
                        and speeds[tid]["speed_frame"] <= i
                    ):
                        label += f"  {speeds[tid]['speed_kmh']:.1f} km/h"
                    cv2.rectangle(pic, (x, y), (r, b), color, 1, cv2.LINE_AA)
                    cv2.circle(pic, ((x + r) // 2, b), 3, color, -1)
                    length = cv2.getTextSize(label, 0, 0.45, 1)[0][0]
                    left = max(0, min(x, w - length - 8))
                    top = max(18, y)
                    cv2.rectangle(
                        pic, (left, top - 18), (left + length + 8, top), (24, 33, 37), -1
                    )
                    cv2.putText(
                        pic, label, (left + 4, top - 5), 0, 0.45, color, 1, cv2.LINE_AA
                    )
                board[t : t + h, l : l + w] = pic
                elapsed = data["times"][i - 1]
                cv2.putText(
                    board,
                    f"{len(tracks)} tracks   /   {data['fps']:.1f} fps",
                    (770 if not wide else 1015, 78 if not wide else 22),
                    0,
                    0.46,
                    (205, 184, 162),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    board,
                    f"{elapsed:05.2f} s",
                    (1006, 50),
                    0,
                    0.65,
                    (211, 222, 227),
                    1,
                    cv2.LINE_AA,
                )
                cv2.line(board, (1110, 43), (1248, 43), (62, 77, 85), 5)
                cv2.line(
                    board,
                    (1110, 43),
                    (1110 + round(138 * i / len(data["frames"])), 43),
                    (193, 225, 94),
                    5,
                )
                writer.write(board)
                meter.update(i, len(data["frames"]))
    finally:
        writer.release()
        cap.release()
    check = open_video(tmp)
    try:
        if (
            int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(data["frames"])
            or not check.read()[0]
        ):
            raise OSError("Dashboard export verification failed.")
    finally:
        check.release()
    tmp.replace(path)
    return path


def runs(root):
    """Only offer completed sessions, including legacy V5 runs."""
    out = []
    for name in ("v5", "v6", "v6_1", "v6_2"):
        for file in (root / "outputs" / name).glob("*/summary.json"):
            d = file.parent
            if (d / "dashboard.mp4").is_file() and (d / "vehicle_counts.csv").is_file():
                out.append(d)
    return sorted(out, key=lambda d: (d / "summary.json").stat().st_mtime, reverse=True)


def clip_bounds(size):
    w, h = size
    if w / h > 0.95:
        factor = min(782 / w, 460 / h)
        W, H = round(w * factor), round(h * factor)
        return (806 - W) // 2, (498 - H) // 2, W, H
    factor = min(405 / w, 720 / h)
    W, H = round(w * factor), round(h * factor)
    return (405 - W) // 2, (720 - H) // 2, W, H


def cached(key, out, stride):
    for folder in runs(ROOT):
        path = folder / "tracks.json"
        if not path.exists():
            continue
        try:
            data = read(path)
            if data.get("key") != key or data.get("scanner") != {
                "version": "6.1-final",
                "line": COUNT_LINE,
                "stride": stride,
            }:
                continue
            names = [s["file"] for samples in data["samples"].values() for s in samples]
            if not all(
                Path(n).parent == Path("candidates") and (folder / n).is_file() for n in names
            ):
                continue
            (out / "candidates").mkdir(exist_ok=True)
            for n in names:
                shutil.copyfile(folder / n, out / n)
            dump(out / "tracks.json", data)
            print("Reusing saved tracks and plate candidates", flush=True)
            return data
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def job(config):
    global ROOT, COUNT_LINE, WEIGHTS
    meter = Meter()
    meter.begin("Preparing")
    out = config.parent
    spec = read(config)
    ROOT = out.parents[2]
    WEIGHTS = ROOT / "models" / WEIGHTS.name
    cv2.setNumThreads(3)
    video = Path(spec["source"])
    if not video.is_file():
        raise ValueError("The selected video is missing.")
    print("Checking the recording", flush=True)
    key = digest(video)
    COUNT_LINE = spec["count"]
    mode = spec["mode"]
    if mode not in ("demo_assumed", "timing_only", "measured_distance"):
        raise ValueError("Invalid speed mode.")
    metres = {
        "timing_only": None,
        "demo_assumed": 10.0,
        "measured_distance": spec["distance"],
    }[mode]
    cal = dict(
        key=key,
        mode=mode,
        metres=metres,
        demo=mode == "demo_assumed",
        gates=[spec["start"], spec["end"]],
    )
    if mode == "measured_distance" and not metres:
        raise ValueError("Enter a measured distance.")
    if mode == "measured_distance" and spec.get("validated") and spec.get("limit", 0) > 0:
        cal.update(validated=True, limit=float(spec["limit"]))
    make_lines(cal, [1, 1])
    dump(out / "current_gates.json", cal)
    data = cached(key, out, spec["stride"]) if spec["reuse"] else None
    meter.end()
    reused = data is not None
    if reused:
        meter.device = "Cache"
    if data is None:
        if not (ROOT / "models" / "plate_detector.pt").exists():
            raise FileNotFoundError(
                "Place models/plate_detector.pt in the project folder before processing a new recording."
            )
        print("Loading the detection models", flush=True)
        meter.begin("Loading models")
        data = detect(video, out, key, argparse.Namespace(stride=spec["stride"]), meter)
    meter.begin("Reviewing plates")
    counts, speeds, lines = analyze(data, cal)
    print("Reviewing the best plate images", flush=True)
    session = None
    warning = ""
    try:
        session = country_session()
    except Exception as exc:
        warning = f"Plate text and region model unavailable. {exc}"
        print(warning, flush=True)
    info = review(data, out, session, counts, regions=spec.get("regions", True))
    for row in counts.values():
        row["speed_mode"] = mode
    write_results(out, counts, speeds, info)
    print("Rendering the dashboard", flush=True)
    meter.end()
    meter.begin("Exporting")
    render(video, out, data, counts, speeds, info, lines, cal, meter)
    meter.end()
    perf = meter.report()
    if not reused:
        perf.update(data["scan_metrics"])
        perf["tracking_fps"] = round(
            len(data["frames"]) / max(0.001, meter.phases["Tracking"]), 2
        )
    dump(out / "performance.json", perf)
    down = sum(e["direction"] == "DOWN" for e in counts.values())
    summary = dict(
        source=video.name,
        performance=perf,
        reused=reused,
        frames=len(data["frames"]),
        fps=data["fps"],
        down=down,
        up=len(counts) - down,
        total=len(counts),
        timed=sum(k in speeds for k in counts),
        mode=mode,
        plates=sum(t in info for t in counts),
        direct_plates=sum(info.get(t, {}).get("plate_status") == "Direct" for t in counts),
        review_links=sum(info.get(t, {}).get("plate_status") == "Review link" for t in counts),
        withheld_speeds=sum(bool(speeds.get(t, {}).get("speed_note")) for t in counts)
        if metres
        else 0,
        warning=warning,
        ocr_reads=sum(bool(info.get(t, {}).get("ocr_text")) for t in counts),
        region_suggestions=sum(
            info.get(t, {}).get("country", "Unknown") != "Unknown" for t in counts
        ),
    )
    dump(out / "summary.json", summary)
    print("Finished", flush=True)


if __name__ == "__main__":
    job(Path(sys.argv[1]).resolve())
