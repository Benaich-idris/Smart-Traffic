# Smart Traffic 6.2

## Launch from the project root

    conda activate vehicle-tracking-gpu
    python -m smart_traffic

On Windows, Start_Smart_Traffic_GPU.cmd in the project root checks CUDA before
opening the app. The Python entry point can also use CPU. Keep the existing
environment. requirements-desktop.txt lists only the Qt desktop dependency.

## Plate OCR and PDF report

Select Open video and run Analyze video once, even if the app opens with an older recording. Older reports show Not run. Reuse tracks is on by default. Compatible V6.1 or V6.2 scans can supply the original crops, so you can rerun OCR without repeating detection. If a match is unavailable the app rescans the video. Each run gets a new output folder.

The same CCT-S v2 Global ONNX model reads plates and suggests regions on CPU after tracking. No new Python packages or EasyOCR installation are required. Disabling region suggestions leaves text recognition enabled. The first analysis needs internet access if the existing model file is missing. With an unavailable model the counts, images and timings remain usable.

- Up to five distinct frames are selected by quality. The plate must be at least 70 by 15 pixels and reach 45% of the best crop quality. Each frame has one vote, even if two views are identical.
- The original and corrected views must agree on 4 to 10 characters (A to Z and digits only). Each character and the first end marker must reach 0.85 after averaging both views. Mean character score must reach 0.95. At least three distinct votes and 75% of all eligible frames must agree on the exact same text. Settings are at the top of smart_traffic/ocr.py.
- Read means the vote passed. Uncertain, Too few frames, Review link, No image and Unavailable keep the text blank. No letter or digit is invented. Repeated errors can pass these filters. Check the photograph before using a result.
- Monitor shows the latest OCR. History accepts a plate search with or without spaces. Click a row to compare crops. Analytics counts accepted strings. PDF report exports the full session with images, reads, frame votes, scores, regions and timing. The OCR score is the mean of supporting frame scores, independent of the region score. Neither is a calibrated accuracy estimate.
- vehicle_counts.csv and plate_review.csv include ocr_text, ocr_score, ocr_votes, ocr_frames and ocr_status. The latter file also includes candidates from tracks without a crossing. Use vehicle_counts.csv to count vehicles. Preserve leading zeros by importing ocr_text as text. summary.json gives ocr_reads.

For a local check on traffic5.mp4 using stored V6.1 CPU tracks, V6.2 exported all 530 frames and 12 crossings. Seven of eight directly linked plates passed. One had two votes out of four. A separate candidate was held for identity review and three motorcycles had no crop. These results are specific to this recording and tracker.

## First comparison

1. Select Open video and choose videos/traffic5.mp4. The initial screen can show an older saved result.
2. Keep the same yellow counting line and cyan timing line as in V6. Leave the yellow line linked to timing gate B. For comparison with the previous run select Demo (10 m assumed). Use Timing only for uncalibrated recordings.
3. Enable Reuse tracks for identical footage. Keep Scan plates every frame off if it was off in V6.1. Keep Suggest plate regions enabled. Click Analyze video.
4. Watch the progress bar. FPS and estimated time remaining apply to the active stage. Elapsed time covers the entire job. GPU load, when nvidia-smi is available, covers the whole graphics card. A missing percentage does not indicate CPU fallback. Check the device shown during Tracking.
5. Open Analytics for full totals and processing time. Monitor shows only crossings through the current playback time. Select a crossing in History and choose View plate frame to pause on the capture frame, or Replay crossing to start one second before the count. Space toggles playback, R restarts, F toggles full screen, and Escape leaves full screen.

## How to interpret the results

- The vehicle model processes every frame at 960. A small background queue decodes upcoming frames. The plate model uses a 960 input and scans eligible vehicles every fourth frame far from the yellow line, every second frame closer to it, and every frame near it. When any eligible vehicle triggers a scan, the detector sees the band containing all eligible vehicles. Dense mode runs on every frame with eligible vehicles.
- Plate ranking uses original-resolution crops, sharpness and detector confidence. Low-confidence patches that match the surrounding body paint can be rejected. The physical plate can be small. The program does not invent text or restore missing details.
- Direct means the detector associated the image with that track. Review link means a possible match from another, uncounted track based on class, time, repeated spatial overlap and at least two confident crops. It never changes counts or merges speed data. The region is withheld for this candidate. Inspect both the vehicle and earlier plate frame before using it. Direct images can also be wrong. Region scores are model suggestions.
- Analytics distinguishes direct images and candidates to check. In summary.json, plates includes both. See direct_plates and review_links for the separate totals. The CSV includes plate_status and plate_source_id.
- Timed means two gate times were recorded. Review gates means the speed was withheld, for example if a vehicle was clipped at the frame edge. The event details and CSV give the reason. A dash can indicate a missing gate. Demo assumes 10 metres and its speeds are illustrative.
- To estimate speeds on a fixed camera, position both timing gates over measured road marks spanning the same lane. Enter the actual distance along the road in metres and use a normal-speed recording. The calculation is 3.6 times metres divided by elapsed video seconds. The yellow line can be independent of gate B. Check estimates against a known reference before enabling alerts. The software cannot validate calibration automatically. These estimates are unsuitable for enforcement.

## Files and troubleshooting

The folder button opens the selected run. V5 and V6 results remain available. New runs go to outputs/v6_2 under a unique timestamp. Each run contains dashboard.mp4, vehicle_counts.csv, plate_review.csv, original and enhanced crops, summary.json, plate_checks.json, performance.json, tracks.json and the desktop worker log. The PDF button saves a report. Keep identifiable vehicle images and exports private.

Reuse works with compatible V6.1 tracks for identical source bytes, plate scan mode and yellow line. Turn it off after changing detector weights or tracker settings and when benchmarking. Missing region weights can trigger the existing one-time model download. Existing models/plate_detector.pt, yolo11n.pt and optional bytetrack_custom.yaml are loaded from the project root. If analysis fails, check analysis.log in the latest run folder.

From the project root run the offline checks with the command below.

    python -m unittest discover -s tests -v

## Earlier V6.1 checks on the supplied clip

On the 530-frame traffic5 recording, the CPU run using standard ByteTrack returned the same tracks, timestamps, 12 crossings and 11 gate timings as the local V6 baseline. Plate detector calls decreased from 265 to 225. There were eight direct images and one candidate for review. The taxi crop changed from door lettering to the front plate. One gate timing had an edge-clipped vehicle and the app withheld its speed. These are observations on one recording. GPU hardware, tracker configuration and library versions can change the outcome.

## Model references

- https://github.com/ankandrew/fast-plate-ocr
- https://huggingface.co/Koushim/yolov8-license-plate-detection
