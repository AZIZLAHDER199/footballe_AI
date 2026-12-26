<div align="center">

<img src="docs/assets/onze-banner.svg" alt="ONZE — Football analysis studio" width="100%">

<br>

<img src="docs/assets/technologies.svg" alt="Python 3.12, YOLO, PyTorch, OpenCV, ONNX Runtime, FastAPI and NiceGUI" width="100%">

<br><br>

**Turn match footage into a clearer view of the game.**

[Features](#what-it-does) · [Architecture](#how-it-works) · [Screenshots](#the-studio) · [Get started](#get-started) · [Limitations](#limitations--next-steps)

</div>

ONZE is a local-first football video analysis studio by **Abdelaziz Lahder**. It brings player and ball detection, tracking, tactical visualisation, replay review and match reporting together in one desktop-friendly application. Run analysis on a supported local CPU or GPU, or send an explicitly selected job to Google Colab when more GPU capacity is needed.

> **Privacy by design:** video analysis stays on your computer by default. Colab is an opt-in workflow: the video is uploaded to your Google Drive when you choose to prepare and upload a job. Live analysis remains local.

## What it does

- Detects players, goalkeepers, referees and the ball in match footage.
- Associates detections over time to build player tracks and visualise movement.
- Provides team and roster tools, player statistics, speed and distance estimates, and a tactical minimap.
- Includes live analysis, replay review and VAR-style review assistance.
- Exports analysis reports and video artifacts for further review.
- Supports CPU, locally available GPU acceleration, and a resumable Google Colab workflow.

## How it works

### Application architecture

```mermaid
flowchart LR
    V[Match video or live source] --> UI[ONZE Studio<br/>NiceGUI interface]
    UI --> API[Local FastAPI service]
    API --> SEL{Compute route}
    SEL -->|CPU| CPU[Local CPU inference]
    SEL -->|Available and selected| GPU[Local GPU inference]
    SEL -->|User opts in| JOB[Colab job package]
    JOB --> DRIVE[Google Drive]
    DRIVE --> COLAB[Google Colab GPU notebook]
    COLAB --> RESULTS[Results archive]
    RESULTS -->|Import on user's computer| API
    CPU --> PIPE[Analysis pipeline]
    GPU --> PIPE
    API -->|Live stays local| PIPE
    PIPE --> DET[Detection and tracking]
    DET --> INS[Teams, pitch, movement and tactics]
    INS --> OUT[Studio, replay, reports and exports]
```

### Detection and tracking pipeline

```mermaid
flowchart LR
    A[Video frames] --> B[Frame sampling and preprocessing]
    B --> C[YOLO object detection]
    C --> D[Detection filtering and association]
    D --> E[Tracks over time]
    E --> F[Team and player analysis]
    E --> G[Camera motion and pitch mapping]
    F --> H[Statistics and tactical views]
    G --> H
    H --> I[Annotated video, report and exports]
```

Object detections are the observations; tracking links observations across sampled frames. Tactical measurements and on-screen overlays are derived from those tracks, so they depend on footage quality, sampling, calibration and model output.

### Compute options

| Route | Where inference runs | Notes |
|---|---|---|
| CPU | On your computer | Works without a supported NVIDIA GPU; processing time depends on the model and footage. |
| Local GPU | On your computer | GPU is used when available and passes the application’s runtime check. |
| Google Colab | In a Colab GPU runtime | An explicit export/upload/import workflow; requires Google Drive access. Finished intermediate work can be resumed. |
| Live analysis | On your computer | Remains local; it is not routed through Colab. |

### Measured demo figures

The validated application recording uses **25 FPS source footage**, while offline analysis samples **5 frames per second**. In a separate live-mode run, the detector completed **6.10 inference passes per second**. These figures describe different stages, not a single end-to-end FPS score; they are observations from the recorded setup, not a hardware-independent performance guarantee.

## The studio

Screenshots below are captured from the real application. Select any image to open it at full size.

<table>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/dashboard.jpg"><img src="docs/screenshots/dashboard.jpg" alt="ONZE main dashboard" width="100%"></a><br><b>Dashboard</b><br>Review match analysis and navigate the studio.</td>
<td width="50%" align="center"><a href="docs/screenshots/import.jpg"><img src="docs/screenshots/import.jpg" alt="Video import screen" width="100%"></a><br><b>Video import</b><br>Choose a local match video for analysis.</td>
</tr>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/compute.jpg"><img src="docs/screenshots/compute.jpg" alt="CPU, GPU and Google Colab compute settings" width="100%"></a><br><b>CPU, GPU and Colab</b><br>Choose where an offline analysis runs.</td>
<td width="50%" align="center"><a href="docs/screenshots/tracking.jpg"><img src="docs/screenshots/tracking.jpg" alt="Player detection and tracking overlays" width="100%"></a><br><b>Detection and tracking</b><br>Inspect detections and player tracks on the pitch.</td>
</tr>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/minimap.jpg"><img src="docs/screenshots/minimap.jpg" alt="Tactical minimap" width="100%"></a><br><b>Tactical minimap</b><br>See player positions in a pitch-oriented view.</td>
<td width="50%" align="center"><a href="docs/screenshots/roster.jpg"><img src="docs/screenshots/roster.jpg" alt="Player roster" width="100%"></a><br><b>Player roster</b><br>Review and organise player identities.</td>
</tr>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/statistics.jpg"><img src="docs/screenshots/statistics.jpg" alt="Player and match statistics" width="100%"></a><br><b>Statistics</b><br>Explore player and team analysis.</td>
<td width="50%" align="center"><a href="docs/screenshots/replay-var.jpg"><img src="docs/screenshots/replay-var.jpg" alt="Replay and VAR assistance" width="100%"></a><br><b>Replay and VAR assistance</b><br>Review important moments with supporting context.</td>
</tr>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/live-analysis.jpg"><img src="docs/screenshots/live-analysis.jpg" alt="Live match analysis" width="100%"></a><br><b>Live analysis</b><br>Follow locally processed live footage.</td>
<td width="50%" align="center"><a href="docs/screenshots/live-sources.jpg"><img src="docs/screenshots/live-sources.jpg" alt="Live analysis source selection" width="100%"></a><br><b>Live sources</b><br>Configure an available local live source.</td>
</tr>
<tr>
<td width="50%" align="center"><a href="docs/screenshots/report.jpg"><img src="docs/screenshots/report.jpg" alt="Match analysis report" width="100%"></a><br><b>Reports</b><br>Review a concise summary of the analysis.</td>
<td width="50%" align="center"><a href="docs/screenshots/exports.jpg"><img src="docs/screenshots/exports.jpg" alt="Analysis export options" width="100%"></a><br><b>Exports</b><br>Access generated analysis artifacts.</td>
</tr>
</table>

## Get started

### Requirements

- Windows is supported by the included `Lancer.cmd` launcher; other platforms can start the Python module directly.
- Python 3.12 is recommended for the pinned dependencies.
- A working local model is required for inference. Model weights are intentionally not included in this repository.
- GPU acceleration depends on compatible hardware and a matching PyTorch installation. The default Windows PyTorch package in `requirements.txt` is CPU-only.

### Install and launch

```powershell
git clone https://github.com/itsazizlahder-hash/footballe_AI.git
cd footballe_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.studio --open
```

On Windows, you can instead run `Lancer.cmd` after installing the dependencies. To launch without automatically opening a browser, run `python -m app.studio`. Place the model files required by your selected configuration in `models/`; see `models/registry.yaml` and `models/put_models_here.txt`. The studio creates local analysis data under `outputs/`.

### Google Colab

Use the studio’s Colab option to prepare a job, then upload it to your Google Drive and run `notebooks/Onze_Colab.ipynb` with a GPU runtime. Import the resulting archive back into the studio. The notebook uses the commit recorded in the job, so that commit must be available on GitHub.

**Before uploading:** the selected video is transferred to your Google Drive. Confirm that you have permission to share it. ONZE does not upload video automatically; Colab analysis requires the user to choose the export and upload workflow.

## Project structure

| Path | Purpose |
|---|---|
| `app/` | Analysis pipeline, studio UI, inference, tracking, reports and exports |
| `camera_movement_estimator/`, `view_transformer/` | Camera motion and pitch-coordinate transformation |
| `player_ball_assigner/`, `team_assigner/`, `trackers/` | Tracking and entity/team assignment components |
| `speed_and_distance_estimator/` | Movement measurements |
| `models/` | Model registry and configuration; weights are supplied separately |
| `notebooks/` | Google Colab analysis notebook |
| `tests/` | Automated tests and validation helpers |
| `docs/` | Project documentation and application screenshots |
| `studio/` | Local studio assets |

## Limitations & next steps

- Detection and tracking quality varies with camera angle, occlusion, resolution, lighting and model choice. Track IDs and derived statistics should be reviewed rather than treated as ground truth.
- Speed, distance and tactical positions depend on camera and pitch calibration; broadcast footage can make precise measurements difficult.
- Offline analysis processes sampled frames, so brief events between samples may be missed. Live throughput varies by hardware and model.
- No model weights, private footage or generated match outputs are bundled. Obtain and configure appropriate weights separately, and check their license and usage terms.
- The Colab route requires Drive access, internet connectivity and an available Colab GPU; free-tier availability is not guaranteed.

Future improvements include broader evaluation across camera types and match conditions, clearer confidence and calibration indicators, and more systematic reporting of accuracy and runtime performance.

## Demo

The demonstration recording is available locally in `demo_video/ONZE_Demonstration.mp4`; it is not currently linked from a public video host. A public link can be added here when one is available.

## Credits

**Abdelaziz Lahder** — project author and maintainer. Required upstream and third-party attribution is retained in the relevant source files and assets.
