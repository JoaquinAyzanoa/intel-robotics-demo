# ERH 2026 — Anomaly photo capture tools

Tools built during the ERH 2026 Intel Physical AI hackathon to collect
anomaly-detection photos (good / defect Duplo bricks) with the SO-101 arm and
3 cameras, using Physical AI Studio's drivers. Nothing here modifies the
Physical AI Studio repository.

## Contents

```
anomaly-capture/
  teach_capture.py     Teach & Capture app (main tool): teach a path with the
                       leader arm, mark photo points, then replay it
                       automatically and save photos as GOOD or DEFECT.
  run_teach.sh         Starts teach_capture.py with Studio's backend Python.
  capture_ui.py        Simple manual photo UI for one USB camera (G/D keys, crop).
  extract_frames.py    Pulls photos out of Studio-recorded LeRobot datasets.
  crop_dataset.html    Local crop editor with a shared crop per camera/pose.
  train_anomaly.py     Inventories photos, fits and tests per-view models, and inspects a brick locally.
  sort_demo.py        Serves the local demo and routes detector results to Pi0.5.
  sort_demo.html      Inspection view with Start, Stop, and an anomaly heatmap.
  backups/teach_*/     Read-only backup of the approved path and its settings.
data/datasets/
  bricks_teach/        Photos from Teach & Capture (the real dataset).
  bricks/              Folder used by capture_ui.py / extract_frames.py.
```

## Teach & Capture

Run the commands in this guide from the repository root.

The launcher uses the repo-local Studio backend when available, and also
supports a checkout at `~/physical-ai-studio`. Set up the Studio backend environment
and configure the robots, cameras, and an environment in Studio. Leave Studio's
teleoperation or recording page before connecting the arms in Teach & Capture.
Cameras may stay open in Studio.

```bash
anomaly-capture/run_teach.sh
# open http://127.0.0.1:8766
```

1. **Connect arms**.
2. **Start teach** → move the leader arm; press **M** at each inspection pose;
   **Finish** saves `teach_path.json`.
3. Choose **GOOD (G)** or **DEFECT (D)**, place a brick, press **Run (R)**.
   **Esc** = STOP (the follower holds its position).
4. **Disconnect arms** before going back to Studio.

Per camera: role (Static = 1 photo per run, Wrist = photo at every marked
point, Off), digital zoom (1×–4×) and click-to-center on the live view.

Approved settings: speed 1.5×, settle 0.5 s, tripod 2× centered on the green
plate, side 1.5×, gripper 1× (see `teach_config.json`).

Output layout (one folder per camera / photo point, Anomalib `Folder` ready):

```
bricks_teach/good/side_camera/run_<time>.png
bricks_teach/good/tripod_camera/...
bricks_teach/good/gripper_camera_p1/...   gripper_camera_p2/...
bricks_teach/defect/... (same folders)
```

Train one Anomalib model per camera/point, e.g.
`Folder(name="p1", root="data/datasets/bricks_teach", normal_dir="good/gripper_camera_p1", abnormal_dir="defect/gripper_camera_p1")`.

**The live demo must reuse the same path and capture settings** (path, zoom,
center, camera resolution, white balance/exposure, lighting) so demo photos
look like the training photos.

### Restore the approved path

```bash
cp anomaly-capture/backups/teach_20261205_155222/teach_*.json data/datasets/bricks_teach/
chmod u+w data/datasets/bricks_teach/teach_*.json
```

`studio_setup_snapshot.json` in the backup records the Studio camera
resolutions and serial numbers used.

## Local anomaly detection

Start with **PatchCore**. Fit one model per camera and inspection pose so each model
learns what a normal brick looks like in that view. The pipeline scales each
view's score using good validation images, then takes the highest score for the
brick. It calibrates the decision on validation bricks and reports false rejects
and missed defects on separate test bricks.

From the repository root, prepare an isolated environment and supply the local
backbone checkpoint once. Training and inspection read local files and run without
network access.

```bash
uv venv --python 3.13 data/.venv-anomaly
uv pip install --python data/.venv-anomaly/bin/python "anomalib[openvino]==2.8.0"
```

For a disconnected laptop, bring a wheelhouse built for its OS, CPU architecture,
and Python version. With Python 3.13 already installed, use
`uv pip install --offline --no-index --find-links data/wheelhouse --python data/.venv-anomaly/bin/python "anomalib[openvino]==2.8.0"`.

The default PatchCore checkpoint path is `data/backbones/wide_resnet50_2-95faca4d.pth`.
Use `--weights` to point to a copy elsewhere. The optional PaDiM baseline uses
`data/backbones/resnet18-f37072fd.pth`. These are the official TorchVision weights.
[PatchCore backbone weights](https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth) ·
[PaDiM backbone weights](https://download.pytorch.org/models/resnet18-f37072fd.pth)

### Set the inspection crop

Open `anomaly-capture/crop_dataset.html` from disk in Chrome or Edge. Choose
`data/datasets/bricks_teach/` and grant the browser access to that folder. The editor
loads any existing `crops.json` there. Drag a box for each camera view and check
it across multiple photos. Include room for the brick's expected positions and
all defects that need to be visible.

Click **Save crops.json** to write the settings into the selected dataset folder.
The trainer automatically reads them from that folder. Use
`--crops /path/to/crops.json` to select a different file. The trainer crops its
input images before fitting and embeds the crop settings in `inspection.json`.
Pass original photos to inspection so it can apply the same crop once. The
editor leaves the source photos intact.

### Train and inspect

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --list
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all
```

For an augmented run, use the same dataset and seed as the baseline:

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all --augment-copies 4
```

This keeps each good training photo and adds four variants in each view, after
the crop. Use `--augment-copies` without a number for four variants.
Each variant uses mild brightness and contrast changes (up to 5%), saturation
changes (up to 6%), hue shifts (about 4°), rotations (up to 10° in either direction), and translations
(up to 2% of each image dimension). The transform keeps the original crop in
view. Augmentation uses temporary files and leaves the source dataset, validation
and test photos, and inference preprocessing unchanged.

The defaults use `data/datasets/bricks_teach/` and write each trained model set into a
new folder under `data/anomaly-models/`. Use `--root` for a different collection folder.
Training uses the brick-only mask by default. It replaces the green plate and
background with gray using the visible non-green brick silhouette. Pass
`--no-mask` to use the entire crop, or `--green-plate` to keep the entire plate
interior. Inspection applies the mask saved in the model manifest.
Training defaults to CPU. Use `--device xpu` on a laptop with an XPU-enabled
PyTorch installation. Evaluation and inspection use OpenVINO CPU by default.

Each complete capture has the same `run_*.png` name across all views. Capture good
bricks across the colors, shapes, and placements you plan to accept. Keep lighting
and inspection poses consistent. If you photograph one physical brick on multiple
runs, list those runs in `data/datasets/bricks_teach/brick_groups.csv` with columns
`run,brick_id`, using the filename stem as `run`. Use one ID for all captures of
that brick and include all runs. The split will keep those captures together.
The trainer fits on about 80% of the good brick groups and holds out about 10%
each for validation and test. Defective groups are split between validation
and test. With one run per brick, the filenames are sufficient. Collect several examples
of each likely defect so validation and test tell you more than whether the
code ran.

Copy the completed model folder as a unit. It contains an `inspection.json`
manifest with the relative OpenVINO model paths, the threshold, the capture splits,
and test metrics. Use the printed manifest path to inspect a saved run:

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py \
  --manifest /path/to/inspection.json --inspect-run run_20261205_155829
```

For an unlabeled brick, use `--inspect-dir /path/to/photos`, containing
`side_camera.png`, `tripod_camera.png`, `gripper_camera_p1.png`, and
`gripper_camera_p2.png`. The command prints a JSON decision and each view's score.

## Other tools

The manual camera UI and frame extractor save to `data/datasets/bricks` by
default. Use `--out` for another dataset folder.

```bash
uv run anomaly-capture/capture_ui.py                  # http://127.0.0.1:8765
uv run anomaly-capture/extract_frames.py --list                        # Studio datasets
uv run anomaly-capture/extract_frames.py --dataset "good bricks" --label good --camera top --times 0,0.5,1
```

## Notes

- Studio's shared camera service delivers RGB; the app converts to BGR before
  saving (fixed bug: red/blue were swapped in an early version).
- Gripper camera (Innomaker UVC): lock white balance/exposure with
  `v4l2-ctl -d /dev/video10 -c white_balance_automatic=0 -c auto_exposure=1 ...`.
