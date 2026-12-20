# Installation and model files

Run the commands from the repository root. The application expects `smart_traffic/`, `models/` and `outputs/` under this directory. Keep the existing GPU environment if the application already runs. In that case skip to **Verify the installation**.

## New environment

The following examples use PowerShell, Conda and Python 3.11. Use a different environment name if the suggested one already exists. Choose one PyTorch build.

### NVIDIA GPU with CUDA 12.6 wheels

```powershell
conda create -n vehicle-tracking-gpu python=3.11 pip -y
conda activate vehicle-tracking-gpu
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu126
```

The reference Windows laptop used a GTX 1650 Ti with 4 GB VRAM. For other systems, choose a compatible pair from the [PyTorch build list](https://pytorch.org/get-started/previous-versions/). The Windows launcher expects the environment name above and checks CUDA.

### CPU

```powershell
conda create -n smart-traffic-cpu python=3.11 pip -y
conda activate smart-traffic-cpu
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
```

### Common dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

The requirements list declares the application dependencies and includes `requirements-desktop.txt` for Qt. It is a set of compatibility ranges, not a frozen copy of a workstation. Avoid installing several OpenCV distributions in the same environment. The GUI uses PySide6. Plate reading uses ONNX Runtime and requires no EasyOCR installation.

## Model files

The following command requests network access and downloads only missing files. The helper checks SHA-256 against the project's reference copies and refuses to replace an existing file. Only use model files from sources you trust.

```powershell
python tools/check_setup.py --download
```

If a host is unavailable, copy the reference weights from your existing installation. For manual setup, use the paths below. The helper contains the three expected hashes.

| Relative destination | Source |
| --- | --- |
| `yolo11n.pt` | [Ultralytics YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) |
| `models/plate_detector.pt` | [Koushim best.pt](https://huggingface.co/Koushim/yolov8-license-plate-detection/blob/main/best.pt), renamed locally |
| `models/cct_s_v2_global.onnx` | [FastPlateOCR CCT-S v2 Global](https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global.onnx) |

If a checksum differs, compare the local model and source release before proceeding. A different trained detector can be intentional. The helper verifies the reference files only. Never load an untrusted checkpoint to identify it.

The engine uses `bytetrack_custom.yaml` from the root when available. Otherwise it uses Ultralytics' built-in ByteTrack settings. Create a local `videos` directory or select a video elsewhere in the file picker. The application creates the run directories when processing begins.

## Verify the installation

```powershell
python tools/check_setup.py
python -m unittest discover -s tests -v
python -m smart_traffic
```

Add `--require-cuda` to the setup check to require a successful CUDA operation. Without it the checker accepts a CPU installation. The 29 automated checks cover application logic, including simultaneous crossings, uncertain OCR and PDF output. They do not run the full video pipeline.

For an end-to-end check, open a local video, disable track reuse, analyze it, then open the latest session and export a PDF. Compare the number of processed frames and crossing events with the input and visual review. Inspect `analysis.log` inside the new run directory if the worker fails.

## Common issues

- **CUDA unavailable** — Check the active Conda environment and the PyTorch build. A working NVIDIA driver alone does not establish that PyTorch can use it.
- **Missing module** — Start from the repository root with `python -m smart_traffic`. Running a module file directly can break package imports.
- **No OCR text** — Compare the crop and vote counts in History. Too few readable frames or inconsistent readings can correctly leave the text empty.
- **Earlier results visible** — Choose the new session. Disable track reuse after replacing detector weights or changing tracker settings.
