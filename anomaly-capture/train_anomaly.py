"""Train and run local brick inspection on Teach & Capture photos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
EXCLUSIONS = REPO_DIR / "configs/anomaly-excluded-runs.json"
LABELS = ("good", "defect")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
APPEARANCE_AUGMENTATIONS = ("add-glare", "reduce-glare", "strong-contrast", "black-white")
BLACK_WHITE_CUTOFF = 24
DEFAULT_ROTATION_DEGREES = 10.0
BACKBONES = {
    "patchcore": ("wide_resnet50_2", "wide_resnet50_2-95faca4d.pth"),
    "padim": ("resnet18", "resnet18-f37072fd.pth"),
    "dinomaly": ("vit_small_patch14_reg4_dinov2", "dinov2_vits14_reg4_pretrain.pth"),
}
Crop = tuple[float, float, float, float]


@dataclass
class Capture:
    run: str
    label: str
    images: dict[str, Path] = field(default_factory=dict)


def capture_photos(root: Path) -> Iterator[Path]:
    for label in LABELS:
        for path in sorted((root / label).glob("*/*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path


def read_captures(root: Path) -> list[Capture]:
    excluded = json.loads(EXCLUSIONS.read_text())
    indexed: dict[tuple[str, str], Capture] = {}
    for path in capture_photos(root):
        if path.stem in excluded:
            continue
        label = path.parent.parent.name
        view = path.parent.name
        key = label, path.stem
        capture = indexed.get(key)
        if capture is None:
            capture = indexed[key] = Capture(path.stem, label)
        if view in capture.images:
            raise ValueError(f"{label}/{view} contains duplicate images for {capture.run}")
        capture.images[view] = path
    return list(indexed.values())


def remove_excluded(root: Path) -> None:
    if not root.is_dir():
        raise ValueError(f"Dataset folder not found: {root}")
    excluded = json.loads(EXCLUSIONS.read_text())
    archive = root.parent / ".excluded" / root.name
    files = [(photo, archive / photo.relative_to(root)) for photo in capture_photos(root) if photo.stem in excluded]
    for _, dest in files:
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Excluded photo already exists at {dest}. Move that copy before retrying.")
    for photo, dest in files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        photo.rename(dest)
        print(f"Removed {photo.relative_to(root)}: {excluded[photo.stem]}")
    print(f"Moved {len(files)} excluded photos to {archive}.")


def split_captures(captures: list[Capture], groups_file: Path, seed: int) -> dict[str, list[Capture]]:
    brick_ids = {}
    if groups_file.is_file():
        with groups_file.open(newline="") as file:
            reader = csv.DictReader(file)
            if not {"run", "brick_id"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{groups_file} needs run and brick_id columns")
            for row in reader:
                run, brick = (row["run"] or "").strip(), (row["brick_id"] or "").strip()
                if not run or not brick or run in brick_ids:
                    raise ValueError(f"{groups_file} contains an empty or duplicate run entry")
                brick_ids[run] = brick
        missing = {capture.run for capture in captures} - brick_ids.keys()
        if missing:
            raise ValueError(f"Missing brick IDs for {', '.join(sorted(missing))}")

    by_brick = defaultdict(list)
    for capture in captures:
        by_brick[brick_ids.get(capture.run, capture.run)].append(capture)
    defect = [brick for brick, runs in by_brick.items() if any(run.label == "defect" for run in runs)]
    good = sorted(set(by_brick) - set(defect))
    defect.sort()
    if len(good) < 3 or len(defect) < 2:
        raise ValueError(
            f"Have {len(good)} good-only and {len(defect)} defective brick groups. "
            "At least three good-only and two defective groups are needed to fit, validate and test separately."
        )
    rng = random.Random(seed)
    rng.shuffle(good)
    rng.shuffle(defect)
    held_out = max(1, round(len(good) * 0.10))
    split_ids = {
        "fit": good[2 * held_out :],
        "validation": good[:held_out] + defect[: len(defect) // 2],
        "test": good[held_out : 2 * held_out] + defect[len(defect) // 2 :],
    }
    return {split: [run for brick in bricks for run in by_brick[brick]] for split, bricks in split_ids.items()}


def read_crops(path: Path | None, views: list[str]) -> dict[str, Crop]:
    if path is None:
        return {}
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1 or not isinstance(config.get("views"), dict):
        raise ValueError(f"Unsupported crop settings in {path}")
    crops = {}
    for view in views:
        values = config["views"].get(view)
        if not isinstance(values, list) or len(values) != 4 or any(
            type(value) not in {int, float} or not math.isfinite(value) for value in values
        ):
            raise ValueError(f"Missing or invalid crop for {view} in {path}")
        left, top, right, bottom = values
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Crop for {view} is outside the image or empty")
        crops[view] = (left, top, right, bottom)
    return crops


def crop_bounds(size: tuple[int, int], crop: Crop) -> tuple[int, int, int, int]:
    width, height = size
    left, top, right, bottom = crop
    return math.floor(left * width), math.floor(top * height), math.ceil(right * width), math.ceil(bottom * height)


def load_rgb(path: Path, crop: Crop | None) -> Any:
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    return image.crop(crop_bounds(image.size, crop)) if crop is not None else image


def green_plate_mask(photo: Any, *, coverage: tuple[float, float] = (0.40, 0.95)) -> Any:
    """Find the green plate in the crop and fill its outline around the brick."""
    import cv2
    import numpy as np
    from PIL import Image

    hsv = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, (38, 45, 27), (91, 255, 255))
    width = max(3, round(min(green.shape) * 0.018) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    sealed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(sealed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No green plate is visible inside the inspection crop.")
    outline = cv2.convexHull(max(contours, key=cv2.contourArea))
    filled = np.zeros_like(green)
    cv2.fillConvexPoly(filled, outline, 255)
    if not coverage[0] <= np.count_nonzero(filled) / filled.size <= coverage[1]:
        raise ValueError("The green plate does not fill the expected part of the inspection crop.")
    return Image.fromarray(filled)


def brick_mask(photo: Any, plate_mask: Any, *, coverage: tuple[float, float] = (0.025, 0.25)) -> Any:
    """Use the green plate as a backdrop and fill the non-green brick silhouette."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(photo)
    plate = np.asarray(plate_mask) > 0
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    colored = (
        ((hue < 38) | (hue > 91)) & (saturation >= 28) & (value >= 43)
        & ((red - green >= 6) | (blue - green >= 9))
    )
    seed = (colored & plate).astype(np.uint8) * 255
    width = max(3, round(min(seed.shape) * 0.011) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    closed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No non-green brick is visible inside the plate.")
    filled = np.zeros_like(seed)
    cv2.fillConvexPoly(filled, cv2.convexHull(max(contours, key=cv2.contourArea)), 255)
    inside = (cv2.dilate(filled, kernel) > 0) & plate
    if not coverage[0] <= np.count_nonzero(inside) / np.count_nonzero(plate) <= coverage[1]:
        raise ValueError("The foreground is not the expected brick size. Check for a hand or a blocked brick.")
    return Image.fromarray(inside.astype(np.uint8) * 255)


def image_mask(photo: Any, region: str | None) -> Any | None:
    if region is None:
        return None
    if region == "brick":
        plate = green_plate_mask(photo, coverage=(0.30, 0.95))
        return brick_mask(photo, plate)
    return green_plate_mask(photo)


def manifest_mask_region(manifest: dict[str, Any]) -> str | None:
    return manifest.get("mask_region") or ("plate" if manifest.get("green_plate") else None)


def mask_photo(photo: Any, mask: Any, background: int = 0) -> Any:
    from PIL import Image

    return Image.composite(photo, Image.new("RGB", photo.size, (background,) * 3), mask)


def augment_appearance(photo: Any, rng: random.Random, mask: Any | None, mode: str) -> Any:
    import numpy as np
    from PIL import Image

    luma = np.asarray(photo.convert("L"))
    foreground = np.asarray(mask) > 0 if mask is not None else np.ones(luma.shape, dtype=bool)
    if not foreground.any():
        raise ValueError("Cannot augment an empty foreground.")

    if mode == "black-white":
        return Image.fromarray((luma > BLACK_WHITE_CUTOFF).astype(np.uint8) * 255).convert("RGB")

    rgb = np.asarray(photo, dtype=np.float32) / 255
    if mode == "strong-contrast":
        pivot = np.median(luma[foreground]) / 255
        rgb = pivot + (rgb - pivot) * rng.uniform(1.2, 1.4)
    elif mode == "reduce-glare":
        value = rgb.max(axis=2)
        saturation = (value - rgb.min(axis=2)) / np.maximum(value, 1e-6)
        bright = np.maximum(value - 0.65, 0)
        pale = np.clip((0.55 - saturation) / 0.55, 0, 1)
        compression = rng.uniform(0.50, 0.70) * bright * pale
        rgb *= 1 - (compression / np.maximum(value, 1e-6))[..., None]
    elif mode == "add-glare":
        left, top, right, bottom = mask.getbbox() if mask is not None else (0, 0, *photo.size)
        width, height = right - left, bottom - top
        scale = min(width, height)
        center_x = left + width * rng.uniform(0.35, 0.65)
        center_y = top + height * rng.uniform(0.35, 0.65)
        angle = rng.uniform(0, math.pi)
        y, x = np.ogrid[:photo.height, :photo.width]
        dx, dy = x - center_x, y - center_y
        along = (dx * math.cos(angle) + dy * math.sin(angle)) / (scale * 0.40)
        across = (-dx * math.sin(angle) + dy * math.cos(angle)) / (scale * 0.10)
        glare = (rng.uniform(0.32, 0.60) * np.exp(-0.5 * (along ** 2 + across ** 2)))[..., None]
        rgb += (1 - rgb) * glare
    else:
        raise ValueError(f"Unknown appearance augmentation: {mode}")

    return Image.fromarray(np.rint(255 * np.clip(rgb, 0, 1)).astype(np.uint8))


def augment_photo(
    photo: Any, rng: random.Random, mask: Any | None = None, background: int = 0,
    appearance: str | None = None, rotation_degrees: float = DEFAULT_ROTATION_DEGREES,
) -> Any:
    import numpy as np
    from PIL import Image, ImageEnhance, ImageOps

    photo = ImageEnhance.Brightness(photo).enhance(rng.uniform(0.95, 1.05))
    photo = ImageEnhance.Contrast(photo).enhance(rng.uniform(0.95, 1.05))
    photo = ImageEnhance.Color(photo).enhance(rng.uniform(0.94, 1.06))
    hue_shift = rng.randint(-3, 3)
    if hue_shift:
        hue, saturation, value = photo.convert("HSV").split()
        hue = hue.point([(level + hue_shift) % 256 for level in range(256)])
        photo = Image.merge("HSV", (hue, saturation, value)).convert("RGB")

    width, height = photo.size
    shift_x = rng.uniform(-0.02, 0.02) * width
    shift_y = rng.uniform(-0.02, 0.02) * height
    angle = math.radians(rng.uniform(-rotation_degrees, rotation_degrees))
    cosine, sine = math.cos(angle), math.sin(angle)
    # Fit the whole rotated crop inside the output even when the brick touches an edge.
    scale = min(
        (width - 2 * abs(shift_x)) / (width * cosine + height * abs(sine)),
        (height - 2 * abs(shift_y)) / (height * cosine + width * abs(sine)),
    )
    a, b = cosine / scale, sine / scale
    center_x, center_y = width / 2 + shift_x, height / 2 + shift_y
    # Repeat edge pixels where the inverse transform samples beyond the source crop.
    pad_x = math.ceil((abs(a) * width + abs(b) * height - width) / 2 + abs(a * shift_x + b * shift_y)) + 2
    pad_y = math.ceil((abs(b) * width + abs(a) * height - height) / 2 + abs(-b * shift_x + a * shift_y)) + 2
    padded = Image.fromarray(np.pad(np.asarray(photo), ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge"))
    inverse = (a, b, width / 2 + pad_x - a * center_x - b * center_y,
               -b, a, height / 2 + pad_y + b * center_x - a * center_y)
    augmented = padded.transform(photo.size, Image.Transform.AFFINE, inverse, Image.Resampling.BICUBIC)
    if mask is not None:
        padded_mask = ImageOps.expand(mask, border=(pad_x, pad_y, pad_x, pad_y), fill=0)
        mask = padded_mask.transform(photo.size, Image.Transform.AFFINE, inverse, Image.Resampling.NEAREST)
    if appearance is not None:
        augmented = augment_appearance(augmented, rng, mask, appearance)
    return mask_photo(augmented, mask, background) if mask is not None else augmented


def stage_photos(
    root: Path, view: str, splits: dict[str, list[Capture]], crop: Crop | None, seed: int, augment_copies: int,
    mask_region: str | None = None, appearance_augmentations: tuple[str, ...] = (),
    rotation_degrees: float = DEFAULT_ROTATION_DEGREES,
) -> None:
    rng = random.Random(f"{seed}/{view}")
    for split in ("fit", "validation"):
        for index, capture in enumerate(splits[split]):
            source = capture.images[view]
            copies = augment_copies if split == "fit" and capture.label == "good" else 0
            name = f"{index}{source.suffix}" if copies else source.name
            dest = root / split / capture.label / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if crop is None and mask_region is None:
                dest.symlink_to(source)
                if not copies:
                    continue
            photo = load_rgb(source, crop)
            try:
                mask = image_mask(photo, mask_region)
            except ValueError as error:
                raise ValueError(f"{view}/{source.name}: {error}") from error
            background = 128 if mask_region == "brick" else 0
            if crop is not None or mask is not None:
                prepared = mask_photo(photo, mask, background) if mask is not None else photo
                prepared.save(dest.with_suffix(".png"))
            for variant in range(1, copies + 1):
                appearance = None
                if appearance_augmentations:
                    appearance = appearance_augmentations[(index * copies + variant - 1) % len(appearance_augmentations)]
                augmented = augment_photo(photo, rng, mask, background, appearance, rotation_degrees)
                augmented.save(dest.with_name(f"{index}-aug-{variant}.png"))


def load_dinomaly(weights: Path, size: int) -> Any:
    import torch
    from anomalib.models import Dinomaly

    backbone, checkpoint = BACKBONES["dinomaly"]
    # timm prefers this local Torch Hub cache when TIMM_USE_OLD_CACHE is enabled.
    # Its checkpoint loader adapts the official DINOv2 tensors to the timm encoder.
    with tempfile.TemporaryDirectory(prefix="dinomaly-backbone-") as directory:
        cache = Path(directory) / "checkpoints"
        cache.mkdir()
        (cache / checkpoint).symlink_to(weights)
        previous = torch.hub.get_dir()
        torch.hub.set_dir(directory)
        try:
            return Dinomaly(
                encoder_name=backbone,
                pre_processor=Dinomaly.configure_pre_processor(image_size=(size, size), crop_size=size),
                post_processor=False,
                evaluator=False,
                visualizer=False,
            )
        finally:
            torch.hub.set_dir(previous)


def optimize_dinomaly_export(path: Path) -> Path:
    """Use the required top entries directly instead of sorting the entire anomaly map."""
    import numpy as np
    import openvino as ov
    from openvino import opset11

    model = ov.Core().read_model(path)
    score = model.output("pred_score").get_node().input_value(0).get_node()
    if score.get_type_name() != "ReduceMean":
        return path
    selected = score.input_value(0).get_node()
    if selected.get_type_name() != "Slice" or selected.get_input_size() != 5:
        return path
    ordered = selected.input_value(0)
    topk = ordered.get_node()
    if topk.get_type_name() != "TopK" or ordered.get_index() != 0:
        return path
    attributes = topk.get_attributes()
    if attributes["axis"] != 1 or attributes["mode"] != "max" or attributes["sort"] != "value":
        return path

    bounds = [selected.input_value(index).get_node() for index in range(1, 5)]
    if any(node.get_type_name() != "Constant" or node.get_data().size != 1 for node in bounds):
        return path
    start, end, stride, axis = (int(node.get_data().item()) for node in bounds)
    count = ordered.get_partial_shape()[1]
    if (start, stride, axis) != (0, 1, 1) or not count.is_static or not 0 < end < count.get_length():
        return path

    partial = opset11.topk(topk.input_value(0), np.int64(end), 1, "max", "value", "i64")
    score.input(0).replace_source_output(partial.output(0))
    model.validate_nodes_and_infer_types()
    optimized = path.parent.with_name("openvino-topk") / path.name
    optimized.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, optimized, compress_to_fp16=False)
    return optimized


def fit_view(
    view: str, model_name: str, device: str, out: Path, size: int, weights: Path,
    splits: dict[str, list[Capture]], seed: int, crop: Crop | None, augment_copies: int, steps: int,
    mask_region: str | None = None, appearance_augmentations: tuple[str, ...] = (),
    rotation_degrees: float = DEFAULT_ROTATION_DEGREES,
) -> Path:
    import torch
    from anomalib.data import Folder
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Padim, Patchcore

    torch.manual_seed(seed)
    settings: dict[str, Any] = {"default_root_dir": str(out / view / "logs"), "logger": False}
    if model_name == "dinomaly":
        model = load_dinomaly(weights, size)
        settings.update(max_steps=steps, limit_val_batches=0)
    else:
        model_type = {"patchcore": Patchcore, "padim": Padim}[model_name]
        model = model_type(
            backbone=BACKBONES[model_name][0],
            pre_trained=False,
            pre_processor=model_type.configure_pre_processor(image_size=(size, size)),
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        extractor = model.model.feature_extractor.feature_extractor
        state = torch.load(weights, map_location="cpu", weights_only=True)
        expected = extractor.state_dict()
        extractor.load_state_dict({key: value for key, value in state.items() if key in expected})

    if device == "xpu":
        from anomalib.engine import SingleXPUStrategy, XPUAccelerator

        settings.update(accelerator=XPUAccelerator(), strategy=SingleXPUStrategy())
    else:
        settings.update(accelerator=device)

    with tempfile.TemporaryDirectory(prefix="brick-fit-") as directory:
        root = Path(directory)
        stage_photos(
            root, view, splits, crop, seed, augment_copies, mask_region,
            appearance_augmentations, rotation_degrees,
        )
        data = Folder(
            name=view,
            root=root,
            normal_dir="fit/good",
            normal_test_dir="validation/good",
            abnormal_dir="validation/defect",
            test_split_mode="from_dir",
            val_split_mode="same_as_test",
            train_batch_size=8,
            eval_batch_size=8,
            num_workers=0,
        )
        engine = Engine(**settings)
        engine.fit(model=model, datamodule=data)
        if model_name == "dinomaly":
            model.cpu()
        exported = engine.export(
            model=model,
            export_type=ExportType.OPENVINO,
            export_root=out / view,
            input_size=(size, size),
            onnx_kwargs={"opset_version": 18},
        )
    if exported is None or not exported.is_file():
        raise RuntimeError(f"OpenVINO export did not produce a model for {view}")
    if model_name == "dinomaly":
        exported = optimize_dinomaly_export(exported)
    return exported.resolve()


def inferencers(paths: dict[str, Path], device: str) -> dict[str, Any]:
    from openvino import Core

    core = Core()
    # PatchCore's patch distance calculation can return invalid scores at reduced CPU precision.
    settings = {"INFERENCE_PRECISION_HINT": "f32"} if device.upper() == "CPU" else {}
    return {view: core.compile_model(path, device, settings) for view, path in paths.items()}


def predict_view(
    image: Any, model: Any, size: int, crop: Crop | None, mask_region: str | None = None,
) -> tuple[float, Any]:
    import numpy as np
    from PIL import Image

    if crop is not None:
        image = image.crop(crop_bounds(image.size, crop))
    mask = image_mask(image, mask_region)
    if mask is not None:
        image = mask_photo(image, mask, 128 if mask_region == "brick" else 0)
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    tensor = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    prediction = model(tensor)
    if mask is None:
        score = float(prediction[model.output("pred_score")].item())
    else:
        output = model.output("anomaly_map")
        anomaly_map = prediction[output].copy()
        height, width = anomaly_map.shape[-2:]
        inside = np.asarray(mask.resize((width, height), Image.Resampling.NEAREST)) > 0
        score = float(anomaly_map[..., inside].max())
        anomaly_map[..., ~inside] = 0
        prediction = dict(prediction)
        prediction[output] = anomaly_map
    if not math.isfinite(score):
        raise ValueError("Model returned a non-finite anomaly score")
    return score, prediction


def score_views(
    images: dict[str, Path], models: dict[str, Any], size: int, crops: dict[str, Crop], mask_region: str | None = None,
) -> dict[str, float]:
    scores = {}
    for view, model in models.items():
        scores[view], _ = predict_view(load_rgb(images[view], None), model, size, crops.get(view), mask_region)
    return scores


def metrics(scored: list[tuple[str, float]], threshold: float) -> dict[str, int | float]:
    tp = sum(label == "defect" and score >= threshold for label, score in scored)
    fp = sum(label == "good" and score >= threshold for label, score in scored)
    fn = sum(label == "defect" and score < threshold for label, score in scored)
    tn = len(scored) - tp - fp - fn
    return {
        "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def calibrate(scored: list[tuple[str, float]]) -> float:
    # One high anomaly score is sufficient. Tune on whole-brick validation labels.
    candidates = {score for _, score in scored}

    def rank(threshold: float) -> tuple[float, float, float]:
        values = metrics(scored, threshold)
        return values["f1"], values["recall"], threshold

    return max(candidates, key=rank)


def brick_score(scores: dict[str, float], normal_scales: dict[str, float]) -> float:
    return max(score / normal_scales[view] for view, score in scores.items())


def train(args: argparse.Namespace, captures: list[Capture], views: list[str]) -> None:
    if args.model == "dinomaly":
        os.environ["TIMM_USE_OLD_CACHE"] = "1"
    complete = [capture for capture in captures if set(views).issubset(capture.images)]
    print(f"Using {len(complete)} complete runs; excluding {len(captures) - len(complete)} incomplete runs.", flush=True)
    splits = split_captures(complete, args.groups or args.root / "brick_groups.csv", args.seed)
    crop_file = args.root / "crops.json"
    crops = read_crops(args.crops or (crop_file if crop_file.is_file() else None), views)
    weights = (args.weights or DATA_DIR / "backbones" / BACKBONES[args.model][1]).resolve()
    if not weights.is_file():
        raise ValueError(f"Local backbone weights missing at {weights}. See the README for the expected file.")
    args.out.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{args.model}-", dir=args.out)).resolve()
    paths = {}
    for view in views:
        print(f"Fitting {args.model} for {view} with {len(splits['fit'])} good runs "
              f"and {args.augment_copies} augmented copies per training image.", flush=True)
        paths[view] = fit_view(
            view, args.model, args.device, output, args.size, weights, splits, args.seed, crops.get(view),
            args.augment_copies, args.steps, args.mask_region,
            tuple(args.appearance_augmentations), args.rotation_degrees,
        )

    models = inferencers(paths, args.infer_device)
    validation_views = [(run.label, score_views(run.images, models, args.size, crops, args.mask_region)) for run in splits["validation"]]
    normal_scales = {
        view: statistics.median(scores[view] for label, scores in validation_views if label == "good") or 1.0
        for view in views
    }
    validation = [(label, brick_score(scores, normal_scales)) for label, scores in validation_views]
    threshold = calibrate(validation)
    test = [
        (run.label, brick_score(score_views(run.images, models, args.size, crops, args.mask_region), normal_scales))
        for run in splits["test"]
    ]
    manifest = {
        "model": args.model,
        "image_size": args.size,
        "augment_copies": args.augment_copies,
        "rotation_degrees": args.rotation_degrees,
        "seed": args.seed,
        "threshold": threshold,
        "normal_scales": normal_scales,
        "crops": crops,
        "views": {view: str(path.relative_to(output)) for view, path in paths.items()},
        "splits": {name: [f"{run.label}/{run.run}" for run in runs] for name, runs in splits.items()},
        "validation": metrics(validation, threshold),
        "test": metrics(test, threshold),
    }
    if args.model == "dinomaly":
        manifest.update(steps_per_view=args.steps, backbone=BACKBONES[args.model][0])
    if args.mask_region:
        manifest["mask_region"] = args.mask_region
    if args.appearance_augmentations:
        manifest["appearance_augmentations"] = args.appearance_augmentations
    if "black-white" in args.appearance_augmentations:
        manifest["black_white_cutoff"] = BLACK_WHITE_CUTOFF
    manifest_path = output / "inspection.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["test"], indent=2))
    print(f"Local inspection manifest: {manifest_path}")


def inspect(args: argparse.Namespace, captures: list[Capture]) -> None:
    if args.manifest is None:
        raise ValueError("Pass --manifest with the exported inspection.json")
    manifest = json.loads(args.manifest.read_text())
    paths = {view: args.manifest.parent / model for view, model in manifest["views"].items()}
    if args.inspect_run:
        matches = [capture for capture in captures if capture.run == Path(args.inspect_run).stem]
        if len(matches) != 1:
            raise ValueError(f"Expected one saved capture run named {args.inspect_run}")
        images = matches[0].images
    else:
        images = {view: args.inspect_dir / f"{view}.png" for view in paths}
    missing = [view for view in paths if view not in images or not images[view].is_file()]
    if missing:
        raise ValueError(f"Missing inspection views: {', '.join(missing)}")
    scores = score_views(
        images, inferencers(paths, args.infer_device), manifest["image_size"], manifest.get("crops", {}),
        manifest_mask_region(manifest),
    )
    score = brick_score(scores, manifest["normal_scales"])
    threshold = manifest["threshold"]
    print(json.dumps({"result": "defect" if score >= threshold else "good",
                      "score": score, "threshold": threshold, "views": scores}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="inventory capture runs and views")
    mode.add_argument("--remove-excluded", action="store_true",
                      help="move excluded runs out of the dataset into the sibling .excluded folder")
    mode.add_argument("--all", action="store_true", help="train and calibrate all views")
    mode.add_argument("--view", help="train and calibrate one view")
    mode.add_argument("--inspect-run", help="score a saved Teach & Capture run")
    mode.add_argument("--inspect-dir", type=Path, help="score a folder with one <view>.png per view")
    parser.add_argument("--root", type=Path, default=DATA_DIR / "datasets/bricks_teach")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "anomaly-models")
    parser.add_argument("--manifest", type=Path, help="inspection.json from a trained model set")
    parser.add_argument("--groups", type=Path, help="CSV mapping run names to physical brick IDs")
    parser.add_argument("--crops", type=Path, help="crop editor settings (default: crops.json in the dataset folder)")
    parser.add_argument("--weights", type=Path, help="local torchvision backbone checkpoint")
    parser.add_argument("--model", choices=BACKBONES, default="patchcore")
    parser.add_argument("--device", choices=("xpu", "cpu", "mps"), default="cpu")
    parser.add_argument("--infer-device", default="CPU", help="OpenVINO device for validation or inspection")
    parser.add_argument("--size", type=int, help="image size (default: 256, or 252 for Dinomaly)")
    parser.add_argument("--steps", type=int, default=200, help="Dinomaly optimizer steps per view (default: 200)")
    parser.add_argument("--seed", type=int, default=42)
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--green-plate", action="store_const", dest="mask_region", const="plate",
                        help="keep and score only the inside of the green plate")
    region.add_argument("--brick-only", action="store_const", dest="mask_region", const="brick",
                        help="replace the plate with gray and score the visible non-green brick (default)")
    region.add_argument("--no-mask", action="store_const", dest="mask_region", const=None,
                        help="use the entire crop without masking")
    parser.set_defaults(mask_region="brick")
    parser.add_argument(
        "--augment-copies", type=int, nargs="?", const=4,
        help="copies per good training image (4 if enabled without a count)",
    )
    parser.add_argument(
        "--appearance-augmentations", nargs="+", choices=APPEARANCE_AUGMENTATIONS, default=(),
        help="cycle these additional effects on fitting copies (defaults to one copy per effect)",
    )
    parser.add_argument(
        "--rotation-degrees", type=float, default=DEFAULT_ROTATION_DEGREES,
        help="maximum random rotation in either direction, from 0 to 90 degrees (default: 10)",
    )
    args = parser.parse_args()
    if args.augment_copies is None:
        args.augment_copies = len(args.appearance_augmentations)
    args.root = args.root.expanduser().resolve()
    args.out = args.out.expanduser()
    for name in ("manifest", "groups", "crops", "weights", "inspect_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    if args.size is None:
        args.size = 252 if args.model == "dinomaly" else 256
    if args.size <= 0:
        parser.error("--size must be positive")
    if args.model == "dinomaly" and args.size % 14:
        parser.error("Dinomaly needs an image size divisible by 14")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.augment_copies < 0:
        parser.error("--augment-copies must be zero or positive")
    if not 0 <= args.rotation_degrees <= 90:
        parser.error("--rotation-degrees must be between 0 and 90")
    if args.appearance_augmentations and args.augment_copies == 0:
        parser.error("--appearance-augmentations requires at least one augmented copy")
    if args.groups is not None and not args.groups.is_file():
        parser.error(f"Group file not found: {args.groups}")
    if args.crops is not None and (args.inspect_run or args.inspect_dir):
        parser.error("Inspection uses the crops saved in the model's manifest")

    try:
        if args.remove_excluded:
            remove_excluded(args.root)
            return
        captures = read_captures(args.root) if not args.inspect_dir else []
        views = sorted({view for capture in captures for view in capture.images})
        if args.inspect_run or args.inspect_dir:
            inspect(args, captures)
        elif args.all or args.view:
            selected = [args.view] if args.view else views
            if not selected or set(selected) - set(views):
                raise ValueError(f"Unknown or empty camera views under {args.root}")
            train(args, captures, selected)
        else:
            print(f"Dataset: {args.root}")
            for view in views:
                counts = [sum(run.label == label and view in run.images for run in captures) for label in LABELS]
                print(f"{view:24} {counts[0]:4} good   {counts[1]:4} defect")
            for label in LABELS:
                runs = [run for run in captures if run.label == label]
                complete = sum(set(views).issubset(run.images) for run in runs)
                print(f"{label}: {complete} complete runs, {len(runs) - complete} incomplete")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
