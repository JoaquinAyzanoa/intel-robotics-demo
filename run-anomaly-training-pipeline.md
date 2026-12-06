# Run the brick anomaly training pipeline

The pipeline fits one PatchCore model for each cropped RGB view, calibrates a
brick-level threshold, and exports local OpenVINO models. Training and inspection
use local files. No cloud account or API token is required.

Run the commands below from the repository root.

## 1. Check the dataset and crops

The default dataset is `data/datasets/bricks_teach`. Put accepted bricks under
`good/` and defective bricks under `defect/`. Each run should have the same
filename in all four view folders:

- `side_camera`
- `tripod_camera`
- `gripper_camera_p1`
- `gripper_camera_p2`

If one physical brick was captured more than once, create
`data/datasets/bricks_teach/brick_groups.csv` with the columns `run,brick_id`.
Use the filename stem for `run`, include every run, and reuse the same
`brick_id` for all captures of that physical brick. This keeps each brick in a
single split. About 80% of the good brick groups are used for fitting, with
about 10% each for validation and test. Defective groups are split between
validation and test. The script needs at least three good brick groups and
two defective groups. Collect more examples of each accepted brick type and
defect for a meaningful test.

```bash
python3 anomaly-capture/train_anomaly.py --list
```

`configs/anomaly-excluded-runs.json` lists capture IDs that training and
saved-run inspection skip across all camera views. It includes
`run_20261205_173554`, where a hand covers the brick in the second gripper
view. When you copy an older dataset to another laptop, remove its excluded
photos from the dataset with the same local command:

```bash
python3 anomaly-capture/train_anomaly.py --remove-excluded
```

This moves matching photos to `data/datasets/.excluded/bricks_teach/` for
recovery. Use `--root /path/to/dataset` if the dataset is elsewhere. Repeat
the command after importing an older copy.

Open `anomaly-capture/crop_dataset.html` in Chrome or Edge, choose
`data/datasets/bricks_teach`, and allow local folder access. Check each crop on
several captures. Include the whole brick across its expected placements and
click **Save crops.json**. The trainer reads that file from the dataset folder
and embeds the crops in the exported manifest.

## 2. Prepare the local environment

With `uv` and Python 3.13 available, install the isolated training environment:

```bash
uv venv --python 3.13 data/.venv-anomaly
uv pip install --python data/.venv-anomaly/bin/python 'anomalib[openvino]==2.8.0'
```

For a disconnected machine, bring a `data/wheelhouse/` that matches its platform,
architecture, and Python version, then replace the install command with:

```bash
uv pip install --offline --no-index --find-links data/wheelhouse \
  --python data/.venv-anomaly/bin/python 'anomalib[openvino]==2.8.0'
```

Place the [official Wide ResNet-50-2 checkpoint](https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth)
at `data/backbones/wide_resnet50_2-95faca4d.pth`, or pass its local path with
`--weights`. The trainer reads this checkpoint from disk. CPU is the default
for training and inspection.

## 3. Train the brick-only PatchCore baseline

Use the cleaned dataset and saved crops with zero augmented copies.

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all --seed 42 --augment-copies 0
```

The trainer fills the area around the brick with neutral gray before fitting.
This needs an unobstructed green plate and a brick distinguishable from the
plate by color. The saved model uses the same preprocessing for inspection
and dashboard replay.

Each run prints the path to `data/anomaly-models/patchcore-*/inspection.json`.
The manifest records the split, augmentation count, threshold, and results.
Compare `false_negative` (missed defects) and `false_positive` (rejected good
bricks) on the same validation split to choose a run. Use the held-out test
split to report the chosen run's performance.

### Train on extracted overhead video frames

Use `anomaly-capture/prepare_video_frames.py` with an extracted frame folder
containing `extraction.json`. Confirm that all source videos show good bricks.
The preparation step removes the green plate, centers the brick on a gray
square, and excludes frames in which the brick reaches the frame edge.
The `excluded_plate_free/` folder contains masked copies of those clipped
frames for review. The original video and frame files stay available.
Each source video stays
in a single split. The earlier labeled tripod photos supply defect examples.

```bash
data/.venv-anomaly/bin/python anomaly-capture/prepare_video_frames.py \
  --all-good --frames data/datasets/video-frames.vl8m3XAY --out data/datasets/video-bricks-prepared
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py \
  --root data/datasets/video-bricks-prepared --view overhead_camera \
  --no-mask --augment-copies 0 --seed 42 --out data/training-runs/video-bricks
```

The images in this dataset are already masked. Before using the overhead
model with a new photo, apply the same `prepare_brick_photo` preprocessing
from `prepare_video_frames.py`. Use `--root` with the prepared dataset to
inspect one of its saved frames.

### Previous augmentation experiments

The run that combined added glare, reduced glare, stronger contrast,
black-and-white thresholding, and ±45° rotations is set aside. At thresholds
that caught every validation defect, it caught five of six test defects and
accepted zero of three good bricks. The zero-copy baseline caught five of
six and accepted one of three.

For reproducing the earlier standard augmentation comparison, pass
`--augment-copies 4` with `--rotation-degrees 10`. The trainer generates mild
color changes, shifts, and rotations in temporary copies of the fitting
images.

### Test a green-plate mask

Use `--green-plate` to find the plate inside each saved crop. The trainer
keeps everything inside the filled outline, including the brick and any
defect. It blacks out the exterior before feature extraction. Validation,
test, and replay repeat the preprocessing and use scores inside the plate
to decide whether to reject a brick.

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all \
  --seed 42 --augment-copies 4 --green-plate --out data/training-runs/green-plate
```

The green plate must be visible in the inspection crop. The exported
manifest records the mask setting so the detector and dashboard use it
automatically. OpenCV is required to replay a masked model.

### Train without a mask

Pass `--no-mask` to train on the entire saved crop. Use this mode for datasets
without the green plate or to reproduce the preprocessing of an earlier
unmasked model. For a comparison, use the same split, crops, and augmentation
settings in both runs.

### Compare PaDiM and Dinomaly

Keep the dataset, crop and mask settings, group file, seed, and augmentation
count the same. Save comparison runs outside `data/anomaly-models/` to keep the dashboard
on its currently published model.

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all \
  --model padim --seed 42 --augment-copies 4 --out data/training-runs/padim
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py --all \
  --model dinomaly --seed 42 --augment-copies 4 --steps 200 --out data/training-runs/dinomaly
```

PaDiM uses `data/backbones/resnet18-f37072fd.pth`. Dinomaly uses the local
[DINOv2 Small checkpoint with registers](https://github.com/facebookresearch/dinov2#pretrained-models)
at `data/backbones/dinov2_vits14_reg4_pretrain.pth`. Dinomaly defaults to
252 pixels so the image fits its 14-pixel patches. PatchCore and PaDiM
default to 256 pixels. On compatible Apple hardware, pass `--device mps`
to train Dinomaly on the GPU. The exported detectors can all be compared
with OpenVINO local CPU inference.

## 4. Inspect a brick

Copy the entire selected model folder to the inspection machine. It contains
the manifest and all four exported models. To inspect a saved capture,
replace `<run-id>` with the run's filename stem and `patchcore-XXXX` with the
selected model folder:

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py \
  --manifest data/anomaly-models/patchcore-XXXX/inspection.json --inspect-run '<run-id>'
```

For a new brick, put these uncropped files in a folder:

- `side_camera.png`
- `tripod_camera.png`
- `gripper_camera_p1.png`
- `gripper_camera_p2.png`

```bash
data/.venv-anomaly/bin/python anomaly-capture/train_anomaly.py \
  --manifest data/anomaly-models/patchcore-XXXX/inspection.json --inspect-dir /path/to/photos
```

The command applies the saved crops and prints a `good` or `defect` decision
with the score for each view. Capture inspection photos with the same camera
positions, robot poses, and lighting used for the training photos.

## 5. Run the local sorting demo

Open [the demo page](anomaly-capture/sort_demo.html) directly to preview its
layout. To enable **Start**, launch the local server and open
`http://127.0.0.1:8780`. The page displays the detector result, selected sorting
instruction, and original RGB camera image. For a rejected brick, it overlays
the model heatmap on a grayscale copy and opens the highest-scoring view first.

### Replay a saved inspection

On Ubuntu x86-64, run `bash ./start-demo.command` from the repo after setting
up the Python environment above. Copy the saved detector bundle into
`data/saved-models/` before starting.

On macOS, double-click [`start-demo.command`](start-demo.command) or run it
from the repository root:

```bash
./start-demo.command
./start-demo.command run_20261205_155829
```

The launcher opens a loopback-only browser session on a free port. Capture a
fresh brick with Teach & Capture using the same camera framing and green plate.
Once all four views are saved, click **Start**. The dashboard reads the newest
complete capture each time. Pass a capture ID to replay that specific capture
instead. Replay runs entirely on saved photos. Press Control-C in Terminal when
finished.

The launcher uses PatchCore + AnomalyDINO when
`data/saved-models/patchcore-anomalydino-combination/inspection.json` is
available. If the bundle is absent, the newest trained export in
`data/anomaly-models/` is used, with capture preview available when there is
no trained model. The combination rejects when either model reaches its saved
threshold. The combined score is the largest model score divided by its
threshold, so the combined reject threshold is `1.0`. The dashboard shows
each model’s score and threshold and labels the model behind the heatmap.

To select a particular detector export, run the server directly:

```bash
data/.venv-anomaly/bin/python anomaly-capture/sort_demo.py \
  --manifest data/anomaly-models/patchcore-XXXX/inspection.json \
  --run '<run-id>'
```

Use `--images /path/to/photos` instead of `--run` for uncropped images named
`<view>.png` for each model view. Keep the complete detector bundle next to its
manifest when transferring it. The combination uses OpenVINO for PatchCore and
local PyTorch for AnomalyDINO. It applies the saved camera crops and removes the
green plate before scoring each photo.

### Monitor the laptop

The dashboard shows CPU use, integrated GPU use, NPU / TPU use, RAM use,
thermals, and power draw for the computer running the dashboard server.
On Ubuntu, GPU usage comes from `intel_gpu_top` when `intel-gpu-tools` is
installed and its performance counters are readable. The dashboard otherwise
estimates usage for the DRM clients it can read. Intel NPU use comes from the
`intel_vpu` driver’s busy-time counter. Thermals come from the CPU package or
an ACPI thermal zone. Power is labeled as battery discharge or Intel RAPL CPU
package power, depending on which measurement is available. Missing or
inaccessible readings appear as **Unavailable**.

The timer beside **Start** measures the inspection cycle. In live mode it
switches to elapsed robot action time when the policy starts and keeps the
final duration visible after the action completes or stops.

### Connect a local SmolVLA or Pi0.5 export

1. In Studio, train SmolVLA or Pi0.5 on the SO-101 sorting demonstrations using
   the two task strings below. Export the trained policy and its **runtime export**.
   Unpack the entire export locally and resolve the robot port, calibration
   paths, policy files, and camera devices for the demo machine. For SmolVLA
   offline inference, its OpenVINO export includes the tokenizer. Keep the model
   and tokenizer files with `manifest.json`. Use a PhysicalAI runtime with
   `PolicySource.set_task()`, the device plugins, and local dependencies
   `openvino`, `numpy`, `Pillow`, and `PyYAML`.
2. Present one brick at a fixed pickup spot. The detector must be trained on
   views available **before pickup** and framed the same way as in training.
   If a four-view model includes wrist photos from two different inspection
   poses, live sorting with that model needs the taught capture routine wired
   into the runtime before inference. For the current live entry point, use a
   detector trained on a fixed view available before pickup.
   For example, use `train_anomaly.py --view side_camera` with side-camera
   training captures of the brick at the pickup spot. This fits and calibrates
   the detector for that view.
3. Match each detector view to a distinct RGB camera key in `runtime.yaml`
   with `--camera-view VIEW=CAMERA`. Names that already match need no mapping.
   Use a duration measured from your sorting demonstrations. Stop Studio
   robot control and other software holding the same devices before the demo.

```bash
physical-ai-studio/application/backend/.venv/bin/python anomaly-capture/sort_demo.py \
  --manifest data/anomaly-models/patchcore-XXXX/inspection.json \
  --runtime /path/to/smolvla-runtime/runtime.yaml \
  --policy smolvla \
  --camera-view 'side_camera=side_camera_rgb' \
  --duration 8
```

Replace the illustrative camera name and duration with your own values.
For Pi0.5, use its runtime export and `--policy pi05`. The policy flag checks
that the supplied runtime references the intended policy. Without the flag,
live mode displays the policy name from the model manifest. Replay mode defaults
to previewing the SmolVLA instruction and accepts `--policy pi05` for a Pi0.5 preview.
In live mode one click on **Start** inspects the brick, selects the instruction,
and runs one bounded policy session. The runtime loads the same local policy
for either outcome and receives one of these prompts before it sends actions:

- `good` → “Pick up the brick and place it in the good bin.”
- `defect` → “Pick up the brick and place it in the reject bin.”

Click **Stop** to request that the runtime end the current cycle. Keep the
robot's physical stop accessible. Verify where the brick landed before placing
the next one. Live mode uses a trusted local runtime export and offline policy
files. No hosted services or tokens are required at runtime.
