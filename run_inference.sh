#!/bin/sh

repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 1

python="$repo_dir/.venv/bin/python"
if [ ! -x "$python" ]; then
    python=python3
fi

if [ "$#" -eq 0 ]; then
    set -- "$repo_dir"/test-samples/*.wav
    if [ ! -e "$1" ]; then
        printf '%s\n' "No WAV files found in $repo_dir/test-samples." >&2
        exit 1
    fi
    set -- --top-k 3 "$@"
fi

exec "$python" "$repo_dir/Model Training/inference.py" "$@"
