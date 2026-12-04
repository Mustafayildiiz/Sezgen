# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Sezgen is a FastAPI + Ultralytics YOLO (sliced "deep scan" inference) web app that detects Foreign Object Debris (FOD) on airport runways from uploaded video/images or RTSP/USB camera streams. UI strings, logs and code comments are in Turkish.

## Commands

- Run locally: `python main.py` → http://localhost:8000. Env vars: `SEZGEN_HOST`, `SEZGEN_PORT`, `SEZGEN_RELOAD=true` (uvicorn reload).
- Install: `pip install -r requirements.txt` (a `.venv` exists in the repo dir).
- Docker (CPU): `docker compose up --build -d`; GPU: `docker compose --profile gpu up --build -d sezgen-gpu` (always name the service, otherwise the CPU service also starts and both claim port 8000; build arg `TORCH_INDEX_URL` selects the torch wheel index).
- Health check: `GET /api/health`.
- No test framework or linter is configured. `scripts/verify.py [test_dir]` is an ad-hoc assertion script that drives `src.web.app.state` directly (requires a model in `models/`; uses the tracked `test/IMG_5572_270.jpg`). `scripts/diag.py` is a diagnostic helper. `scripts/evaluate.py` (mAP/P/R on labelled data), `scripts/external_eval.py` (single-class model on leak-filtered FOD-A), `scripts/benchmark.py` (ms/frame, standard vs deep scan) and `scripts/export_onnx.py` (writes `models/<name>_<imgsz>.onnx`) are the model-testing tools; see `docs/TEST_VERISI.md`.
- Dataset/training: `src/voc_to_yolo.py` converts FOD-A Pascal VOC (`dataset/FODPascalVOCFormat-V.2.1`) to YOLO format under `data/yolo`; `configs/data.yaml` defines the 31 classes; `notebooks/FOD_YOLO_Training.ipynb` is the Colab notebook for the single-class Roboflow model.
- Local weights (git-ignored): `best2.pt` (default) = YOLO26m, single class `FOD` (Roboflow FOD Runway Dataset v2), imgsz 960; `best1.pt` = YOLO26m, 31 FOD-A classes, imgsz 640, kept locally but not presented in the README because its validation results are not trusted. The Roboflow test split leaks into training (rotated/mirrored copies, adjacent frames), so never quote its ~0.99 mAP without that caveat. The trusted figure comes from `scripts/external_eval.py` (FOD-A minus look-alikes): mAP50 0.688. Never use `test/` as accuracy evidence.

## Architecture

- `main.py` just launches uvicorn on `src.web.app:app`.
- `src/web/app.py` holds a single global `SystemState` (`state`) containing the detector, the OpenCV capture, logs, `found_items`, `detection_history` and tracker state. A daemon thread (`_playback_worker`) reads frames, runs detection and publishes annotated JPEGs, which `/api/stream` serves as MJPEG (synchronised via `frame_cond`). The frontend (`templates/index.html`, `static/js/app.js`) polls `/api/state` and calls the `/api/*` control endpoints. Locking: `_proc_lock` serialises heavy work (frame read + inference, media load, seek); `lock` guards only short list/state mutations; order is `_proc_lock` → `lock`. Endpoints that do heavy work are plain `def` (threadpool) so the event loop and `/api/state` polling never block. Long jobs expose progress via `state.busy_task(...)` → `busy` in `/api/state` (UI banner); `/api/state?found_rev=&logs_rev=` omits unchanged lists. If inference is slower than real time the worker skips frames (`skip_frames`). Thumbnails are generated in `_record_detections` (new/better tracks only), not in the detector.
- Detection dedup: `_record_detections` / `_match_track` treat detections of the same class with IoU ≥ 0.3 within a frame gap as one physical object (one record, highest-confidence frame kept). Single-image re-analysis (`analyze_current_image`) replaces results instead of accumulating.
- `src/detector.py` `FODDetector`: loads `.pt`/`.onnx` via Ultralytics and, for `.pt`, reads the checkpoint (`train_args`, `train_metrics`, `train_results`) to set imgsz and provide embedded training curves. Two modes: standard full-frame inference, or "deep scan" (`_infer_tiles`: full frame + 20%-overlap tiles of size `imgsz`, one batched `predict`; SAHI is no longer used). Both go through `postprocess_boxes` (conf filter, agnostic NMS, containment suppression). All inference is serialised by `_infer_lock`; for single images `detect_frame(cache_key=...)` caches raw boxes at a low conf so threshold sliders re-filter instantly. `.onnx` models are fixed-resolution: imgsz is parsed from a `_<imgsz>` filename suffix and locked. Without a loaded model it returns the raw frame and no detections.
- Image inputs force deep scan (`enforce_mode_for_media`); the user's previous mode is restored for video/stream.
- `src/risk.py` maps FOD-A class names → Turkish labels, risk level (Yüksek/Orta/Düşük), box colours and runway sector. Its class list must stay consistent with `configs/data.yaml` and the trained model.
- `src/exporter.py` builds CSV/PDF reports from `detection_history`.
- `/api/training-metrics` uses the active model's own CSV (`models/<stem>.csv` or `models/results<N>.csv`, e.g. `best1_640.onnx` → `results1.csv`), then `models/results.csv` (`RESULTS_CSV_PATH`, git-ignored), then training history embedded in the loaded `.pt`.
- Startup model: `MODEL_PATH` if it exists, else `pick_default_model()` in `src/detector.py` (order in `PREFERRED_MODELS`, then first file in `models/`).
- Logo: `src/web/static/img/logo.svg` (favicon), the same mark inline in `index.html` (coloured by `--logo-color`), and `assets/logo/sezgen-{light,dark}.svg` for the README. Keep the three in sync.
- `src/config.py` reads env vars (`MODEL_PATH`, `RESULTS_CSV_PATH`, `DEFAULT_CONF`, `DEFAULT_IOU`, `DEFAULT_ALARM_THRESH`) and creates `models/`, `uploads/`, `reports/` (mounted as volumes in docker-compose). Weights (`.pt`) are git-ignored/uploaded at runtime.

## Conventions

- The project deliberately contains no simulated/fake data: detections, logs and charts must come from a real model and real inputs.
- The project's own code is MIT; Ultralytics is AGPL-3.0, so the README must keep the note about distributing or hosting the two together. Dataset attributions (FOD-A: MIT, Roboflow: CC BY 4.0) live in the README; keep them when editing it. Do not publish screenshots containing third-party stock footage.
- `/api/settings` accepts thresholds as either 0–1 fractions or percentages (values > 1 are divided by 100).
