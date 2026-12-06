#!/bin/bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="$project_dir/physical-ai-studio/application/backend/.venv/bin/python"
mkdir -p "$project_dir/.physicalai-data/recordings"
echo "Authorize native RealSense access for the Studio RGB-D panel."
echo "Use the Start recording button in Studio. Press Control-C here to stop the helper."
/usr/bin/sudo -- "$python" -I -B -u "$project_dir/scripts/record-mac-rgbd.py" ui \
    --replace-idle 2>&1 | /usr/bin/tee -a "$project_dir/.physicalai-data/logs/mac-recording-ui.log"
