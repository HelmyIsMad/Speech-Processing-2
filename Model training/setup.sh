#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
trap 'echo "Installation failed. See the message above."' ERR

PYTHON="python3"
PRIVATE_PYTHON=$(find "../.python-runtime" -type f -path '*/bin/python3.12' -print -quit 2>/dev/null || true)
[ ! -x "$PRIVATE_PYTHON" ] || PYTHON="$PRIVATE_PYTHON"

"$PYTHON" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,14)))' || {
  echo "Python 3.10 - 3.14 is required."; exit 1; }
[ -f requirements.txt ] || { echo "requirements.txt was not found next to this script."; exit 1; }

VENV="../.venv"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r requirements.txt

echo
echo "Installation finished."
echo "  Web app:  ../.venv/bin/python app.py"
echo "  One file: ../.venv/bin/python predict.py voice.wav"
