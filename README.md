# footballe_AI


## Google Colab

Without a working NVIDIA GPU, Onze can prepare an analysis for a Google Colab GPU. You then import the results, and the tactics, report and exports are calculated on your computer. Live mode always stays local.

**Privacy.** The whole video leaves your computer when *you* upload it to Google Drive. Onze never uploads anything. The job contains the video, the camera type, the model names, their SHA-256 and the Git commit. It does not contain player names, rosters, the file name, links or local paths. Metadata already stored inside the MP4 is not removed. Check that you have the right to share the footage.

### Device setting

Click the processor button at the bottom left of the studio.

| Réglage | Behaviour |
|---|---|
| Automatique | Uses the GPU if it passes the test. Otherwise asks where to analyse |
| GPU local | Uses the GPU only. Asks if it fails |
| CPU | Always uses this computer's processor |
| Google Colab | Always offers Colab, even on a PC with a GPU |

The GPU is tested with a real detection at every start, and the result is never saved. On Windows, the PyTorch installed from `requirements.txt` has no CUDA support. For a local NVIDIA card, install the CUDA build of the same version from [pytorch.org](https://pytorch.org/get-started/previous-versions/).

### Steps

1. In the studio, import the MP4. When asked where to analyse it, tick the consent box and click **Analyser sur Google Colab**.
2. Download the job, `onze-….zip`.
3. In Google Drive, create `Onze`, `Onze/jobs` and `Onze/models` in *My Drive*:

   ```text
   My Drive/Onze/
     models/    best.pt, uploaded once
     jobs/      onze-….zip
     progress/  created by the notebook, removed when a job is complete
     results/   created by the notebook
   ```

4. Upload the ZIP to `Onze/jobs`. The first time, also upload `models/best.pt` to `Onze/models`. The TV calibration model (280 MB) and `yolo11n.pt` are downloaded from their public links.
5. Open the notebook with the link shown in the studio, or upload `notebooks/Onze_Colab.ipynb` to [Colab](https://colab.research.google.com).
6. Choose **Runtime > Change runtime type > GPU**, then **Runtime > Run all**, and allow access to Drive. The newest job is used unless you set `JOB`.
7. Download `Onze/results/resultats-….zip` and click **Importer les résultats Colab** in the studio.

If Colab disconnects, choose **Run all** again. Detections, calibration and finished film parts are saved to Drive about every 90 seconds and reused.

On another computer, import the results the same way. Onze asks for the video and accepts the same MP4 or the job ZIP. An import never replaces a finished analysis: it creates a new entry.

The notebook downloads the exact commit recorded in the job, so that commit must be on GitHub. If you use a fork, change `REPO` in the notebook.

### Limits of the free plan

According to the [Colab FAQ](https://research.google.com/colaboratory/faq.html):

- GPU access is heavily restricted and never guaranteed. The GPU model can change.
- A notebook runs for at most 12 hours, and an idle one is stopped earlier. The exact limits vary and are not published.

A free Google account has 15 GB, shared by Drive, Gmail and Photos. Plan for about four times the size of the video.

### Compare a local and a Colab analysis

```text
python -m app.colab_job compare outputs/studio/<first> outputs/studio/<second>
```

Small differences are normal: a GPU and a CPU round numbers differently, and Colab has its own PyTorch version. The versions are recorded in `colab.json`.
