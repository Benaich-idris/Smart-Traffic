# Smart Traffic

A Python desktop application for reviewing traffic recorded by a fixed camera. Draw a line across the road, analyze the recording, then select a crossing to inspect the vehicle, its plate image and the evidence for any text reading.

**Smart Traffic 6.2** · Computer vision project · Windows desktop · CPU or NVIDIA CUDA

## What counts as a crossing?

A vehicle can appear in hundreds of frames. Smart Traffic tracks the bottom center of each bounding box and counts the first confirmed crossing of the selected line segment for each track ID. A tolerance band filters jitter. Each track has its own state, so two cars can cross in the same frame.

| Question | Where to look |
| --- | --- |
| How many vehicles have passed so far? | **Monitor** follows the playback position and shows both directions. |
| What did the camera capture? | **History** opens the vehicle and plate crops, OCR votes and crossing replay. |
| How busy was the whole recording? | **Analytics** groups crossings by vehicle type and time, even when playback is paused. |
| Can I review the results elsewhere? | **PDF report** exports the session. The run folder also contains CSV, JSON and annotated video. |

## Try it on Windows

Already using the working GPU environment? Open PowerShell at the repository root.

```powershell
conda activate vehicle-tracking-gpu
python tools/check_setup.py --require-cuda
python -m unittest discover -s tests -v
python -m smart_traffic
```

For a new machine, use the [installation guide](docs/installation.md). It covers CPU and CUDA builds, model downloads and the optional ByteTrack configuration. A checkout does not include footage, model weights or recorded sessions.

1. Open a recording with a stationary camera and vehicles visible on both sides of the intended counting line.
2. Position the yellow segment across the lanes. Place the cyan timing line upstream. Leave the yellow line linked to the second timing gate for a simple two-line setup.
3. Select **Timing only** unless you know the true road distance. Turn off **Reuse tracks** for the first analysis or after changing models or tracker settings.
4. Select **Analyze video**. After processing, compare a crossing with the video in **History**. For a full count, open **Analytics**.

[Usage, keyboard shortcuts and troubleshooting](docs/usage.md)

## How the analysis works

```mermaid
flowchart TD
    A[Recorded video] --> B[YOLO11n detection and ByteTrack tracking]
    B --> C[Crossings and gate times]
    B --> D[Plate detection and quality ranking]
    D --> E[Crop correction and OCR voting]
    C --> F[Join results by track ID]
    E --> F
    F --> G[Playback, CSV and PDF review]
```

The dashboard runs the analysis in a separate Python process. Detection and tracking run before playback. CUDA can accelerate the two YOLO detectors. ONNX Runtime processes plate text and region predictions on CPU.

**Plate reading.** The worker retains up to five distinct frames per track. Original and corrected views of each frame must agree to cast one vote. The average character score must reach 0.95 and each character must reach 0.85. The winning text needs at least three votes and 75% of eligible frames. With five eligible frames, four must agree. When evidence is weak, the application keeps the available image and leaves the number blank. The alphabet covers A–Z and digits. A region score describes the model's prediction, not the driver's nationality or verified registration.

**Speed.** Average speed in km/h is 3.6 × road distance in metres ÷ elapsed seconds. Measure along the travel path, keep both gates on the same lane and use normal-speed footage. **Demo** assumes 10 m. Its speeds are illustrative and unsuitable for enforcement.

## Example evaluation

One local analysis of a 530-frame recording at 24 fps reused stored trajectories and plate crops. The table describes this run only.

| Observation | Result |
| --- | ---: |
| Crossings | 12 |
| Cars / motorcycles | 9 / 3 |
| Tracks with both gate times | 11 |
| Direct plate images | 8 |
| Additional image requiring an association check | 1 |
| OCR readings that passed the vote | 7 |

Seven accepted readings measure coverage. Estimating recognition accuracy requires independent plate labels. Occlusions can split track IDs and a vehicle that leaves the frame near a gate may lack a reliable time.

## Code map

| Location | Responsibility |
| --- | --- |
| `smart_traffic/dashboard.py` | PySide6 interface, job launch, playback and PDF reports |
| `smart_traffic/engine.py` | Detectors, track association, geometry, timing and exports |
| `smart_traffic/ocr.py` | Character thresholds, voting and abstention |
| `smart_traffic/review.py` | Painted-text rejection, possible track links and timing checks |
| `smart_traffic/runtime.py` | Frame prefetch, scan scheduling and performance measurements |
| `tests/` | Unit and desktop checks using controlled inputs |
| `tools/check_setup.py` | Dependency imports, Torchvision NMS, reference model checks and optional downloads |

## Data handling

Each completed run creates a directory under `outputs/v6_2/`. Use `vehicle_counts.csv` for one row per counted track. The wider `plate_review.csv` can include tracks without a crossing. Import OCR text as a string to retain leading zeros.

Use recordings you are authorized to process. Keep identifying images, plate numbers, raw reports, model files and local paths out of public commits. Review staged changes and redact any example before sharing. The example measurements above contain no plate identifiers.

## Components

[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [ByteTrack](https://arxiv.org/abs/2110.06864) · [Koushim plate detector](https://huggingface.co/Koushim/yolov8-license-plate-detection) · [FastPlateOCR](https://github.com/ankandrew/fast-plate-ocr) · [OpenCV](https://opencv.org/) · [Qt for Python](https://doc.qt.io/qtforpython-6/)

Check the terms of each dependency and model before redistribution.
