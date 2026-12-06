#!/bin/bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if (( $# > 1 )); then
    echo "Usage: $0 [saved-capture-id]" >&2
    exit 2
fi

python="$repo_dir/data/.venv-anomaly/bin/python"
if [[ ! -x "$python" ]]; then
    python="$repo_dir/physical-ai-studio/application/backend/.venv/bin/python"
fi
if [[ ! -x "$python" ]]; then
    python="$(command -v python3 || true)"
fi
if [[ -z "$python" ]]; then
    echo "Python 3 is required to open the saved-capture demo." >&2
    exit 1
fi

exec "$python" -B "$repo_dir/anomaly-capture/sort_demo.py" --run="${1:-}" --port 0 --open-browser
