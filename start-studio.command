#!/bin/bash
set -euo pipefail

STUDIO_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_REPO_DIR="$STUDIO_PROJECT_DIR/physical-ai-studio"
STUDIO_BACKEND_DIR="$STUDIO_REPO_DIR/application/backend"

export STORAGE_DIR="$STUDIO_PROJECT_DIR/.physicalai-data"
export SETTINGS_FILE="$STORAGE_DIR/settings.json"
export STATIC_FILES_DIR="$STUDIO_REPO_DIR/application/ui/dist"
if [ "$(uname -s)" = Darwin ]; then
    export PHYSICALAI_STUDIO_UVC_ONLY=1
    export PYTHONPATH="$STUDIO_PROJECT_DIR/macos-python${PYTHONPATH:+:$PYTHONPATH}"
fi

if [ ! -x "$STUDIO_BACKEND_DIR/.venv/bin/physicalai-studio" ]; then
    echo "Falta instalar el backend de Physical AI Studio."
    exit 1
fi
if [ ! -f "$STATIC_FILES_DIR/index.html" ]; then
    echo "Falta compilar la interfaz de Physical AI Studio."
    exit 1
fi

mkdir -p "$STORAGE_DIR"
chmod 700 "$STORAGE_DIR"
cd "$STUDIO_BACKEND_DIR"

"$STUDIO_BACKEND_DIR/.venv/bin/python" - "$STUDIO_PROJECT_DIR" <<'PY'
import sys
from pathlib import Path

from dotenv import dotenv_values
from settings import merge_user_settings

token = dotenv_values(Path(sys.argv[1]) / ".env").get("HF_TOKEN")
if token:
    merge_user_settings({"huggingface": {"hf_token": token}})
PY

echo "Physical AI Studio: http://localhost:7860"
exec "$STUDIO_BACKEND_DIR/.venv/bin/physicalai-studio" serve --host 127.0.0.1 --port 7860
