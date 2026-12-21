# Football AI pre-flight • 18 December 2026

## Objective and scope

Deliver local-first 11 vs 11 analysis for broadcast or fixed-camera footage. The demo must accept a two-minute TV segment, identify people and the ball, separate teams, pause analysis during replays, and export an annotated MP4, player coordinates, measured statistics, quality warnings and a French coach report. The full application must also process an hour in resumable chunks. Quality gates determine which statistics can be shown.

Base code by Abdullah Tarek, used with permission, adapted and extended by Abdelaziz Lahder. The project owner reports written permission. The original repository contains no licence file. Keep the original permission message with the project records. No licence or permission is inferred for other footage.

## Verification register

PASS means directly verified. FAIL means a check ran and failed. MISSING identifies an unavailable capability or artifact. NOT TESTED marks a check that was not performed. Results describe this session, including fixes and failed first attempts.

| Check | Status | Evidence |
|---|---|---|
| Archive integrity and review | PASS | Read the 14 files and checked the CRC of every entry in Downloads/pack-claude-features.zip. Two additional entries are folders. |
| Local working tree and upstream | PASS | Git 2.45.2.windows.1. git ls-remote origin HEAD and the separate clean original/ checkout resolved to e4799632cdf271cf57f4eb0c4d872cf1b7ab0f17. [Upstream](https://github.com/abdullahtarek/football_analysis). |
| Project read, create, edit | PASS | Created, appended and read outputs/preflight/probe.txt. Created application files and reports. |
| PowerShell, Python, process management | PASS | Ran Python 3.12.4 scripts. Launched a hidden Python sleep process, stopped it by its own PID and verified exit. Ran FFmpeg as a subprocess. |
| Install, internet, download | PASS | pip fetched and installed colorama 0.4.6 into outputs/preflight/deps without changing global packages. Retrieved public images and labels. |
| Local commits | PASS | Isolated git init and git commit --allow-empty under outputs/preflight/git-probe, commit ce0b5b8 using temporary identity. The main worktree already had edits and untracked application code. No main-repo commit or push. |
| Main repo author settings | MISSING | No configured Git name or email was returned. No global settings changed. |
| Tests and benchmarks | PASS | Existing 4 tests passed. Two-frame ONNX CPU smoke at 640 returned 20.0 players plus keepers, 3.5 referees, ball 50%, median 3723.55 ms including initialization. See PROGRESS.md for expanded tests and benchmarks. |
| Initial full pytest discovery | FAIL | It collected the isolated pip probe's third-party tests. Scoped collection to tests/ in pytest.ini. A synthetic recovery test also used an oversized box which correctly triggered the close-up filter. Corrected the fixture. |
| Project suite after fixes | PASS | python -m pytest -q, 9 passed. Includes synthetic VAR, replay pause, votes, class changes, occlusion, cache invalidation, two video parts and damaged part recovery. |
| OS and resources | PASS | Windows 11 Pro 64-bit, 10.0.26300. Intel i5-8365U at 1.60 GHz, 4 physical cores, 8 logical. 15.75 GiB visible RAM, 6.03 GiB available at inspection. C drive 44.29 GiB free at inspection. |
| Local graphics and PyTorch CPU | PASS | Intel UHD Graphics 620, driver 30.0.101.1692. torch 2.9.1+cpu and torchvision 0.24.1. Real inference and training smoke executed. |
| NVIDIA GPU, CUDA tooling | MISSING | No NVIDIA adapter, nvidia-smi or nvcc. torch.version.cuda was None and torch.cuda.is_available() was False. |
| Python and video dependencies | PASS | All eight initial requirements matched exactly. OpenCV 4.12.0.88, NumPy 2.2.6, Ultralytics 8.3.241, supervision 0.27.0, scikit-learn 1.7.1, PyYAML 6.0.2, ONNX 1.20.0 and ONNX Runtime 1.23.2. Additional pins in requirements.txt. FFmpeg 9.1, ffprobe, libx264 available. yt-dlp 2026.12.12 installed. |
| Local Google tools | MISSING | No connected Drive plugin, local synced volume, gcloud, rclone or Chrome debug port was found. Windows accessibility automation did expose the open Colab tab. |
| Colab connection and execution | PASS | Via the open Untitled12.ipynb notebook, connected and executed Python. torch reported Tesla T4. Runtime disk probe reported 112 GiB free. This is temporary storage. |
| Dataset transfer into Colab | PASS | Public test JPEG and label returned HTTP 200 each. Decoded size 1920×1080 and 23 annotation lines. |
| First Google Drive attempt | FAIL | Unauthenticated Drive API returned 403. The open Colab runtime reported no MyDrive. drive.mount raised ValueError, mount failed. |
| Current Drive mount and checkpoint round trip | PASS | User confirmed mount and read/write success in the active session after the initial failure. Accepted as user-verified. No repeat or restart. |
| Independent recheck, Drive free space and private dataset transfer | NOT TESTED | No repeat requested. The disk value above is for Colab scratch storage. No private footage uploaded. |
| Standalone fallback notebook | PASS | training/FootballAI_Colab.ipynb generated with 8 cells. All Python cells parsed and compiled. Includes the public downloader, grouped split, Drive write/read probe and interrupted training test. |
| Complete fallback run in Colab | NOT TESTED | Fallback only. The user confirmed the current Drive setup works. For a future session, run all cells on a GPU and authorize Drive if prompted. Long training is off by default. |
| Weights and real inputs | PASS | SHA-256 values for best.pt and the author sample match README. Both real MP4s decoded. ONNX hash F68FF47AF6A509C72FAAEE952874133B94EFF5BA47E61DA048DC970E0B1413EC. TV clip hash A41DD9944F52B196ECA018E76845796C9222CA6936C775063626ADF2AA525244. |
| Roboflow original version endpoint | FAIL | HTTP 403 on direct request. No legacy credential used. Removed the revoked hardcoded field from the active legacy notebook. Preserved original/ unchanged. |
| [Public four-class dataset](https://huggingface.co/datasets/martinjolif/football-player-detection) | PASS | Downloaded and validated 372 JPEG and YOLO label pairs at e8b8cea002692efd74c945fcdad63e729adc5671. Classes ball, goalkeeper, player, referee. Source credits Roboflow and states CC BY 4.0. See datasets/public/data. |
| Original public split independence | FAIL | Nine filename prefixes occurred in all three original partitions. Regrouped by source prefix into 290 train, 49 validation and 33 test images. Held out 08fd33. Prefixes require independent match verification. |
| Team data and labelled validation | MISSING | No verified target-team match data, separate unseen good-angle match, manual identity, replay, calibration or shot ground truth in the project. The futsal image pack is a different task. |
| Tracking and supporting modules | PASS | Inspected app/, tests/, new_functions/, registry, legacy modules and notebooks. Active backend integrated both replay checks. Minimap and shape are standalone. |
| Saved tracking baseline | FAIL | Recounted non-ball IDs from saved CSVs. Clean 196 IDs, median 12. Broadcast 114 IDs, median 6. Both outside the clean threshold. |
| Training recovery | PASS | Real two-epoch CPU smoke using four public images and randomly initialized yolo11n.yaml at 96 pixels. Interrupted after epoch one. Resumed epoch two, verified saved optimizer and epoch. No model quality inference. |
| Synthetic hour export | PASS | Generated 128x96 at 5 FPS for 3600 seconds. All 18,000 frames decoded after joining 60 one-minute parts. Pipeline 332.758 s, 5.546 s/video minute. Highest sampled Python peak working set 454.1 MiB, excluding FFmpeg. The test detector produced one constant person per frame, one ID of length 18,000 and zero ball frames. This checks chunking and file integrity only. |
| Hour-long real footage, live camera, deployment speed, model accuracy | NOT TESTED | No full match or annotated evaluation set provided. |
| New clean gate | PASS | 30 confirmed IDs, median 149, zero exported switches, 21 raw label changes and 150 continuous samples. See [verification](outputs/clean/verification.json). |
| New TV exports | PASS | 720 H.264 frames, 144 detector samples, 65 paused samples. No paused CSV rows. See [verification](outputs/tv/verification.json). |
| TV quality and cadence | FAIL | 80 IDs, median 13 and 4.7952 Hz with the five-frame stride. This clip does not meet the clean tracking criteria or a strict 5 Hz minimum. |
| Ball coverage and CPU speed | FAIL | 60% clean, 41.772% TV. Fastest ONNX median 1486.28 ms, compared with targets of 80% and below 200 ms. [Detailed results](PROGRESS.md). |

## How the instructions fit together

The archive contains START-HERE-CLAUDE.txt, START-HERE.txt, prompt-fonctions-projet-agent.md, prompt-phase-0-1.md, prompt-ai-builder-11vs11.md, prompt-builder-noms-fleche-live.md, README-11vs11.md, addendum-ai-builder.md, four Python modules, a JSON report and a synthetic minimap PNG. The image and JSON demonstrate synthetic positions and a futsal clip. They do not validate 11 vs 11 calibration.

* The initial audit describes absent weights, missing clips, a different machine's execution restriction and a repo/ directory. The current machine has working assets and original/. The old main.py still loads all frames, relies on cached stubs and hardcoded timing and geometry. The active CLI uses app/ instead.
* The broad feature prompt mentions a finished dashboard. The local tree contains no such application. The saved TV CSV and stats supersede the earlier README row of 138 IDs. Prior 42-banner and zero-false-alert results refer to another clip, absent here.
* The new lower-left mint VAR check and the local upper-left goal indicator are complementary. Retain both, reporting activation count and hold intervals. Minimap and shape source matched the pack. The optional futsal script previously depended on a hardcoded path.
* The latest start file gives tracking proof priority. The Phase 0–1 brief requests a stop at that boundary. Treat the long brief as the roadmap. Recovery infrastructure is included now because the current request explicitly calls for it. Separate training recovery tests from actual model development.
* The newer ball and calibration quality rules override unconditional demo metrics. Never show exact possession, unverified metres, official offside, xG, passes, duels or full-match identity claims from a single feed. Keep footage local unless authorized. No face recognition, paid APIs or embedded credentials.

## Acceptance roadmap

1. **Setup and proof.** Preserve upstream and attribution, pins and configurable registry. Compare ONNX at 1280/960/640 on 15 frames each. Test both real videos. One command exports H.264, contact sheet, CSV, tracker configuration and JSON. Main shots sampled continuously at about 5–6 Hz. Exclude replays, close-ups and VAR. Interpolate overlays. Clean 30 s requires fewer than 40 confirmed person IDs, median length above 20 samples and zero exported team switches. Report raw counts separately.
2. **Small model and team configuration.** Validate disjoint match groups, hold out an unseen good-angle match, include target-team and varied footage. Train a compact four-class model, export ONNX and register it. Target at least 20 players per wide frame, ball coverage at least 80% and below 200 ms/frame CPU. Validate with labelled detections and identity continuity. Configure kits, roster, camera and staff preferences.
3. **Names, calibration and shots.** Manual names.json linked to reliable IDs, live show_names toggle, hide uncertain names. Fixed-camera 4+ correspondences, automatic TV pitch lines/keypoints and smoothed per-second homography with confidence and error on held-out landmarks. Only show metric 105×68 minimap, distances, speed and heatmaps when validated. Otherwise label image coordinates in French. Detect acceleration toward goal with goalkeeper and defender context. Green, red and yellow arrows require reliable ball and calibration. Probability must be validated and below 100%. Measure recall and arrow accuracy on manually labelled shots.
4. **Analytics and reporting.** Pluggable optional ball model, short occlusion prediction, longest loss and coverage. Approximate possession only with validated teams, stable IDs and sufficient ball coverage. Add shape, centroid, compactness, occupied zones, action centre, playing time, heatmaps, per-player clips and a French HTML/PDF coach report with warnings. Test a real two-minute demo and interrupted hour-long match, progress, ETA, memory and resume. Add a ten-second slow-motion VAR aid with calibrated line, explicitly unofficial.
5. **Live and UI last.** Fixed camera or phone with a small model, 5–10 detections/s, 0.5–2 s measured delay. Then broadcast with 2–5 s delay, replay rejection and calibration. Measure actual FPS. Finish the French local interface after backend acceptance, including upload, optional YouTube segment or stream, camera selection, kit confirmation, calibration, names, progress, dashboard, maps, video and downloads. Keep robot camera control and Darija advice as unconfirmed legacy suggestions.

