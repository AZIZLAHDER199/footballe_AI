# Onze: Phase 0 audit and plan

Audit date: 24 December 2026. Revision: `ab28fcd`. No application code was modified.
Every number below was measured on this machine unless a source is named.

## 1. Install result

- Machine: Windows 11 Pro, Intel i7-8665U (4 cores), 15.8 GB RAM, Intel UHD 620, no NVIDIA GPU.
- Python 3.12.16 (added with `uv`, used only by `.venv`), FFmpeg 9.1.
- `pip install -r requirements.txt`: succeeded in 18 min 55 s, no version changed. `pip check`: no broken requirements.
- Tests: **61 passed, 0 failed**, 1 deprecation warning (`httpx` with `starlette.testclient`). Run as three parallel groups covering all six test files.
- Studio: starts on http://127.0.0.1:8765. `/api/health` and `/` answer HTTP 200.
- Python share: **90.3974%** (`python -m app.languages --minimum 90`).

### Disk space on C:

- 3.74 GB free at the start of this session, 4.4 GB after pip finished and its cache was cleared (607.5 MB).
- 4.5 GB free at the end of the audit, after the two downloads and the analysis. It never fell below 3 GB in any check (lowest seen: 3.4 GB).
- The Recycle Bin held 29.45 GB, so the deleted files had not been freed yet. It was not emptied.

## 2. Downloaded files

Both came from the links in the original author's README (github.com/abdullahtarek/football_analysis). Both are ignored by Git.

| File | Bytes | SHA-256 |
|---|---|---|
| `models/best.pt` | 172,628,985 | `53fcd08a5e5283d7bba705f07fc04022a6ab73a2ba2a847d3bc8143c9ecad2eb` |
| `sample/sample_30s.mp4` | 20,341,580 | `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57` |

- **The clip is the original one.** Its SHA-256 equals the value recorded in `app/verify.py`. (A first version of this plan wrongly said it could not be compared.)
- **`best.pt` could not be compared with the original file.** PREFLIGHT.md says it matched a hash in a README, but the current README has only a title and no hash of this file is in the repository. The value above identifies today's download; it does not prove it is the model used for the earlier results.
- `best.pt` was scanned before loading: it references only torch, ultralytics and standard container classes.
- The clip is `08fd33_4.mp4` upstream: 1920x1080, 25 fps, 750 frames, 30 s.

## 3. Baseline measured here

Clip: first 10 s of `sample_30s.mp4`, re-encoded with libx264 (CRF 16). Model: `best.pt`, PyTorch CPU, 1280 px, confidence 0.25, 3 threads. Imported through the studio's own API in TV mode: 250 frames, 50 analysed.

- **Ball coverage: 52%** (26 of 50 analysed frames). This is not precision. Four of those frames have two ball boxes, so some boxes are false.
- **Time per frame, quiet machine: 3,190 ms median** (10 frames, after one warm-up; range 2,549 to 5,630 ms).
- **Time per frame during the studio run: 13,763 ms median** (50 frames, range 3,606 to 24,460 ms). Not a reliable speed figure: the machine was not quiet, the audit's own progress polling ran at the same time, and the full cause was not identified.
- Players and goalkeepers: 21.06 per frame on average. 26 confirmed IDs, median length 50 samples, 0 exported team switches.
- Calibrated frames: 0 of 50, because `pitch.onnx` is missing. Possession was hidden, as intended.
- The annotated video, CSV files and French report were produced.

PREFLIGHT.md reports 60% coverage on the full 30 s clip and 1,486 ms for its fastest ONNX setting, on an i5-8365U. This run used 10 s and PyTorch, so the figures are not directly comparable. The full 30 s clip and ONNX were not measured.

At 3.19 s per frame and 5 frames per second, 90 minutes of video would take about 24 hours for detection alone (calculated, not measured).

Missing-model check: the same clip in fast mode fails with only the message `models\yolo11n.pt`. The studio keeps running, but the user gets no explanation. Phase 1 fixes this.

## 4. Missing files

| File | Expected by | Obtained by a script? |
|---|---|---|
| `models/best.pt` | `models/registry.yaml`, `app/compare.py`, `main.py` | No. Downloaded by hand today |
| `sample/sample_30s.mp4` | `app/studio.py`, `app/benchmark.py`, `app/analysis.py` | No. Downloaded by hand today |
| `models/yolo11n.pt` (5.6 MB) | `app/deployment.py` (fast and live modes) | Yes: `python -m app.assets base`, but without a SHA-256 check |
| `models/yolo11n.onnx` | `app/compare.py`, `app/validate_runtime.py` | Only as a side effect: `python -m app.benchmark --model models/yolo11n.pt` exports it (not run) |
| `models/pitch.onnx` (280 MB) | `app/calibration.py`, `app/studio.py`, `app/live_pitch.py` | Yes: `python -m app.assets pitch`, SHA-256 checked |
| `models/football11n.onnx` / `.pt` | `app/deployment.py`, `app/compare.py` | No. Needs the private `football11n.zip` |
| `sample/tv_botola_0-30.mp4` | `app/studio.py`, `app/analysis.py` | No |
| `sample/broadcast_120s.mp4` | `tests/accept_broadcast.py` | No |
| `sample/demo_10min.mp4` + `.camera.json` | `app/studio.py`, `app/sessions.py` | Yes: `python -m app.prepare_demo` (not run) |
| `datasets/public`, `datasets/grouped` (about 86 MB) | `app/evaluate.py`, `app/compare.py` | Yes: `app.fetch_data`, then `app.prepare_data` (not run) |
| `input_videos/08fd33_4.mp4` | legacy `main.py` | No |

The download links for `pitch.onnx`, `yolo11n.pt` and the public dataset answered today.

## 5. Findings and risks

1. **Fixed model checks in five files.** A newly trained model is refused until all of these agree:
   - `app/compare.py`: archive SHA-256, size 14121407, dataset hash, 65 epochs
   - `app/deployment.py`: ONNX SHA-256, 65 epochs
   - `app/studio.py`: size 14121407, plus the hash from `compare.py`
   - `app/panels.py`: size 14121407
   - `app/validate_runtime.py`: 65 epochs and dataset hash
   - `training/check_drive.ps1` and two tests repeat some of these values. The fix is one versioned manifest read by all of them, with the gate unchanged.
2. **The sample clip is not independent evidence.** Its prefix, `08fd33`, is the held-out test group in `app/prepare_data.py`. The original `best.pt` may have been trained on frames of that match (not verified). Its scores on this clip must not be presented as accuracy.
3. **Ball coverage is not precision.** `ball_percent_sampled_frames` counts any frame with a ball box, including false ones. Phase 2 must report both.
4. **Offline and live differ.** The motion-based ball recovery in `app/observations.py` is used live but not by `app/pipeline.py`.
5. **IDs reset at every cut or replay.** `IdentityTracker.cut()` clears all states, so a player gets a new ID afterwards.
6. **Team colours are fixed once.** `TeamClassifier` runs K-means on the first usable frame and keeps those centres, so a bad first frame affects the whole match.
7. **Memory grows with match length.** `Pipeline.run` keeps every sample in memory. A synthetic estimate with 23 people gives about 440 to 550 MB for 90 minutes, for the samples alone. The earlier one-hour test had only one person per frame.
8. **Directions are not normalised.** Heatmaps and zones add both halves together; the report says so.
9. **`training/check_drive.ps1` controls Chrome** through Windows UI automation and simulated key presses. A literal Python copy would be fragile and need a new dependency.
10. **A small Python margin.** Removing the `.ps1` file (13,940 bytes) will help, without touching `app/languages.py`.
11. **One old notebook has saved outputs** (`football_training_yolo_v5.ipynb`, 3 cells).

## 6. Plan and files per phase

**Phase 1, installation.** `README.md`, new `app/setup.py`, `app/assets.py` (hashes, local path for custom weights), `app/pipeline.py`, `app/studio.py` and `app/detector.py` (French missing-model messages), Python replacement for `check_drive.ps1`, new tests.

**Phase 2, ball.** `app/evaluate.py` and `app/benchmark.py` (one repeatable benchmark), `app/detector.py` (tiling), `app/observations.py` and `app/pipeline.py` (temporal tracking, predicted flag), `training/train_gpu.py`, `training/build_notebook.py`, and the five files in finding 1. Measure input size, tiling, dedicated model and tracking separately, choose on validation, report once on test.

**Phase 3, IDs and corrections.** `app/identity.py`, `app/team_classifier.py`, new `app/corrections.py` (versioned edits with undo), `app/analysis.py`, `app/export.py`, `app/report.py`, `app/studio.py`, `app/inspector.py`, `app/panels.py`. `analysis.build()` already recalculates statistics from saved tracks without detection, so corrections can be applied there.

**Phase 4, full match.** `app/tactics.py`, `app/report.py`, `app/analysis.py`, `app/panels.py` (periods and direction), `app/pipeline.py` (samples on disk), `tests/check_hour.py` (realistic number of people, interruption).

**Phase 5, GPU.** `app/detector.py`, `app/accelerated.py`, `app/live.py`, new `app/remote.py` and a small Python server, `app/panels.py`. `onnxruntime-gpu` replaces `onnxruntime`, so it needs a separate requirements file.

**Phase 6, coach features.** `app/export.py` (clips), `app/tactics.py` and `app/analysis.py` (sprints, then passes), new comparison and translation modules, `app/report.py`. One feature at a time.

## 7. Not tested

- Accuracy (precision and recall): the labelled dataset was not downloaded.
- TV footage, live mode, calibration, GPU, Colab training, Linux, full match.
- Browser checks (`tests/run_browser.py`): they need a browser and the demo analyses.
- The interface was checked over HTTP, not by looking at it in a browser.

## 8. Decisions needed

1. Is there a link or local copy of `football11n.zip` and the TV clips?
2. For `check_drive.ps1`: replace it with a script that only verifies a downloaded archive (recommended), or reproduce the Chrome automation?
3. May Phase 1 download `pitch.onnx` (280 MB)? Without it there is no TV calibration, distance or zone data.
4. Is there labelled footage of a separate match for final testing?
