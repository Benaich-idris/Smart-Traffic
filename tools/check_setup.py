"""Check a local Smart Traffic installation. Network access requires --download."""
import argparse
import hashlib
import importlib
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "models/plate_detector.pt": (
        "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt",
        "2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822",
    ),
    "models/cct_s_v2_global.onnx": (
        "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global.onnx",
        "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
    ),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 128), b""):
            h.update(block)
    return h.hexdigest()


def ensure(path, url, expected, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError("missing, see --download or copy the reference file")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", path.name, flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            tmp = Path(work) / "weights.part"
            with urllib.request.urlopen(url, timeout=60) as source:
                if not source.geturl().startswith("https://"):
                    raise ValueError("expected HTTPS")
                with tmp.open("wb") as output:
                    remaining = 16 * 1024 * 1024
                    while chunk := source.read(131072):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError("unexpected file size")
                        output.write(chunk)
            if digest(tmp) != expected:
                raise ValueError("unexpected download checksum, file discarded")
            with tmp.open("rb") as source, path.open("xb") as output:
                shutil.copyfileobj(source, output)
    if digest(path) != expected:
        raise ValueError("different from the reference weights, existing file left unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing reference weights only")
    parser.add_argument("--require-cuda", action="store_true", help="fail if PyTorch cannot use CUDA")
    args = parser.parse_args()
    print("Python", sys.version.split()[0], sys.executable)
    problems = []
    sys.path.insert(0, str(ROOT))
    for name in ("numpy", "cv2", "PIL", "PySide6", "torch", "torchvision", "ultralytics", "lap",
                 "onnxruntime", "smart_traffic.dashboard"):
        try:
            mod = importlib.import_module(name)
            print("OK", name, getattr(mod, "__version__", "import"))
        except Exception as exc:
            problems.append(f"{name}: {exc}")
    try:
        import torch
        from torchvision.ops import nms
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Compute:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
        if args.require_cuda and device != "cuda":
            raise RuntimeError("CUDA required but unavailable")
        boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]], device=device)
        result = nms(boxes, torch.tensor([0.9, 0.7], device=device), 0.5)
        if result.tolist() != [0]:
            raise RuntimeError("unexpected NMS output")
        print("OK Torchvision NMS on", device)
    except Exception as exc:
        problems.append(f"Torch/Torchvision: {exc}")
    for file, (url, expected) in MODELS.items():
        try:
            ensure(ROOT / file, url, expected, args.download)
            print("OK SHA-256", file)
        except Exception as exc:
            problems.append(f"{file}: {exc}")
    print("Tracker:", "bytetrack_custom.yaml" if (ROOT / "bytetrack_custom.yaml").is_file()
          else "built-in ByteTrack")
    if problems:
        for problem in problems:
            print("CHECK", problem)
        return 1
    print("Setup checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
