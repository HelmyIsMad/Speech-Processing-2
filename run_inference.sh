#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
APP_URL="http://127.0.0.1:4444"

if [ ! -x "$PYTHON" ]; then
  echo "Preparing the virtual environment and installing dependencies..."
  bash "$PROJECT_DIR/Model training/setup.sh"
fi

if command -v curl >/dev/null 2>&1 && curl --silent --fail "$APP_URL" >/dev/null 2>&1; then
  echo "Speaker inference is already running at $APP_URL"
  exit 0
fi

export GRADIO_SERVER_NAME="127.0.0.1"
export GRADIO_SERVER_PORT="4444"
export GRADIO_ANALYTICS_ENABLED="False"

echo "Starting speaker inference at $APP_URL"
exec "$PYTHON" "$PROJECT_DIR/Model training/app.py"
