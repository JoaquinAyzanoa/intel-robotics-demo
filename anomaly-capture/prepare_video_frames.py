"""Prepare a grouped overhead dataset from decoded videos of good bricks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from train_anomaly import DATA_DIR, brick_mask, green_plate_mask, load_rgb, mask_photo, read_captures


VIEW = "overhead_camera"
BACKGROUND = 128


class ClippedBrickError(ValueError):
    """The foreground touches the camera frame edge."""

    def __init__(self, mask: Image.Image) -> None:
        super().__init__("The brick reaches the frame edge.")
        self.mask = mask


@dataclass(frozen=True)
class CenteredBrick:
    image: Image.Image
    source_box: tuple[int, int, int, int]
    center_box: tuple[int, int, int, int]
    canvas_size: int
    silhouette: Image.Image


def center_brick(photo: Image.Image) -> CenteredBrick:
    """Center a complete brick and keep the geometry for projecting heatmaps."""
    plate = green_plate_mask(photo, coverage=(0.18, 1.0))
    mask = brick_mask(photo, plate, coverage=(0.012, 0.40))
    left, top, right, bottom = mask.getbbox()
    margin = max(3, round(min(photo.size) * 0.005))
    if left < margin or top < margin or right > photo.width - margin or bottom > photo.height - margin:
        raise ClippedBrickError(mask)
    width, height = right - left, bottom - top
    side = round(2.5 * max(width, height))
    source_box = (left, top, right, bottom)
    offset_x, offset_y = (side - width) // 2, (side - height) // 2
    brick = mask_photo(photo, mask, BACKGROUND).crop(source_box)
    centered = Image.new("RGB", (side, side), (BACKGROUND,) * 3)
    centered.paste(brick, (offset_x, offset_y))
    return CenteredBrick(
        centered.resize((256, 256), Image.Resampling.LANCZOS), source_box,
        (offset_x, offset_y, offset_x + width, offset_y + height), side, mask.crop(source_box),
    )


def prepare_brick_photo(photo: Image.Image) -> Image.Image:
    return center_brick(photo).image


def prepare_dataset(frames: Path, out: Path, reference: Path, ref_view: str) -> dict[str, Any]:
    extraction = json.loads((frames / "extraction.json").read_text())
    reference_defects = [run for run in read_captures(reference) if run.label == "defect" and ref_view in run.images]
    if len(extraction["clips"]) < 3 or len(reference_defects) < 2:
        raise ValueError("At least three good videos and two labeled overhead defect captures are required.")
    out.mkdir(parents=True, exist_ok=False)
    good_dir = out / "good" / VIEW
    defect_dir = out / "defect" / VIEW
    good_dir.mkdir(parents=True)
    defect_dir.mkdir(parents=True)
    groups = []
    report = {"source": str(frames), "reference": str(reference), "reference_view": ref_view, "clips": [], "reference_defects": []}
    for clip in extraction["clips"]:
        name = clip["clip"]
        decoded = sorted((frames / name).glob("frame-*.png"))
        if len(decoded) != clip["frames"]:
            raise ValueError(f"{name}: recorded {clip['frames']} frames but found {len(decoded)}.")
        rejected = {}
        for frame in decoded:
            original = load_rgb(frame, None)
            try:
                photo = prepare_brick_photo(original)
            except ClippedBrickError as error:
                rejected[frame.stem] = str(error)
                excluded = out / "excluded_plate_free" / name / frame.name
                excluded.parent.mkdir(parents=True, exist_ok=True)
                mask_photo(original, error.mask, BACKGROUND).save(excluded, compress_level=2)
                continue
            except ValueError as error:
                rejected[frame.stem] = str(error)
                continue
            run = f"{name}-{frame.stem}"
            photo.save(good_dir / f"{run}.png")
            groups.append((run, name))
        report["clips"].append({**clip, "usable_frames": len(decoded) - len(rejected), "rejected": rejected})
        print(f"{name}: {len(decoded) - len(rejected)}/{len(decoded)} usable, {dict(Counter(rejected.values()))}", flush=True)

    for capture in reference_defects:
        try:
            photo = prepare_brick_photo(load_rgb(capture.images[ref_view], None))
        except ValueError as error:
            raise ValueError(f"{capture.run} reference defect could not be prepared: {error}") from error
        photo.save(defect_dir / f"{capture.run}.png")
        groups.append((capture.run, capture.run))
        report["reference_defects"].append(capture.run)

    with (out / "brick_groups.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("run", "brick_id"))
        writer.writerows(groups)
    (out / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Prepared {len(groups) - len(reference_defects)} good frames and {len(reference_defects)} reference defects in {out}.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path, help="decoded frame folder containing extraction.json")
    parser.add_argument("--out", required=True, type=Path, help="new prepared dataset folder")
    parser.add_argument("--all-good", required=True, action="store_true", help="confirm all source video clips show good bricks")
    parser.add_argument("--reference", type=Path, default=DATA_DIR / "datasets/bricks_teach")
    parser.add_argument("--reference-view", default="tripod_camera")
    args = parser.parse_args()
    try:
        prepare_dataset(args.frames.resolve(), args.out.resolve(), args.reference.resolve(), args.reference_view)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
