#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Error: .venv not found. Run: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "Starting FedCardio Interactive Major Project Demo on http://127.0.0.1:8000 ..."
exec .venv/bin/python demo_app.py
