#!/bin/bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="$project_dir/physical-ai-studio/application/backend/.venv/bin/python"
recordings_dir="$project_dir/.physicalai-data/recordings"

echo "15-second SO-101 test: pick up the red block and place it in the blue bowl."
echo "Three color views and both depth tracks will be saved locally."
echo "Authorize Mac USB access at the password prompt."
/usr/bin/sudo -v
echo
echo "Clear the Follower's workspace and hold the Leader close to the Follower's starting pose."
echo "Press Return to arm the recorder. Begin the demonstration when Terminal says 'Recording episode 0'."
echo "Press Control-C to stop."
IFS= read -r

mkdir -p "$recordings_dir"
attempt_dir="$(mktemp -d "$recordings_dir/episode-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
dataset_dir="$attempt_dir/dataset"
echo "Saving the test in $dataset_dir"

result=0
/usr/bin/sudo -n -- "$python" -I -B -u "$project_dir/scripts/record-mac-rgbd.py" \
    record "--dataset.root=$dataset_dir" 2>&1 | /usr/bin/tee "$attempt_dir/recording.log" || result=$?

if [[ -d "$dataset_dir" ]]; then
    /usr/bin/sudo -n /usr/sbin/chown -R "$(id -u):$(id -g)" "$dataset_dir"
fi

if (( result != 0 )); then
    echo "The test stopped with an error. Log: $attempt_dir/recording.log"
    exit "$result"
fi

"$python" -I -B - "$dataset_dir" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
metadata = json.loads((root / "meta" / "info.json").read_text())
videos = {name: entry for name, entry in metadata["features"].items() if entry["dtype"] == "video"}
depth = [name for name, entry in videos.items() if (entry.get("info") or {}).get("is_depth_map")
         or (entry.get("info") or {}).get("video.is_depth_map")]
if metadata["total_episodes"] != 1 or len(videos) != 5 or len(depth) != 2:
    raise SystemExit(f"Unexpected saved dataset: {metadata['total_episodes']} episodes, "
                     f"{len(videos)} video tracks, {len(depth)} depth tracks")
for name in videos:
    if not any(file.stat().st_size > 0 for file in (root / "videos" / name).rglob("*.mp4")):
        raise SystemExit(f"Missing or empty video for {name}")
print(f"Saved {metadata['total_frames']} frames in one episode with three RGB and two depth tracks.")
print(root)
PY
