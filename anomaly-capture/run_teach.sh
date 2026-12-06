#!/usr/bin/env bash
# Use the Studio backend environment to run Teach & Capture.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo_dir="$(dirname -- "$script_dir")"
studio_python="$repo_dir/physical-ai-studio/application/backend/.venv/bin/python"
if [[ ! -x "$studio_python" ]]; then
    studio_python="$HOME/physical-ai-studio/application/backend/.venv/bin/python"
fi
if [[ ! -x "$studio_python" ]]; then
    echo "Studio backend Python not found. Create its backend environment first." >&2
    exit 1
fi

if [[ -f "$repo_dir/.physicalai-data/data/physicalai.db" ]]; then
    set -- --storage "$repo_dir/.physicalai-data" "$@"
fi
exec "$studio_python" -I "$script_dir/teach_capture.py" "$@"
