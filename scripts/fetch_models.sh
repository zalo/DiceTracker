#!/usr/bin/env bash
# Download the ONNX models the demo needs (web/model, web/model_fast, web/model_fast_m) from the GitHub release.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-v0.1.0}"
curl -L --fail -o /tmp/dicetracker-web-models.zip "https://github.com/zalo/DiceTracker/releases/download/$TAG/dicetracker-web-models.zip"
unzip -o /tmp/dicetracker-web-models.zip -d web
rm /tmp/dicetracker-web-models.zip
echo "models unpacked; run: python3 web/serve.py"
