#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
trap 'echo "Installation failed. See the message above."' ERR

python3 -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,14)))' || {
  echo "Python 3.10 - 3.14 is required."; exit 1; }
[ -f requirements.txt ] || { echo "requirements.txt was not found next to this script."; exit 1; }

[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt

echo
echo "Installation finished."
echo "  Web app:  venv/bin/python app.py"
echo "  One file: venv/bin/python predict.py voice.wav"
