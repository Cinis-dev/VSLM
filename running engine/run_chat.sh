#!/usr/bin/env bash
# VSLM-1 running engine launcher for Linux / macOS:  ./run_chat.sh
set -e
cd "$(dirname "$0")"

PY=python3
command -v "$PY" >/dev/null 2>&1 || PY=python

if ! "$PY" -c "import torch, tokenizers" >/dev/null 2>&1; then
  echo "Installing the two needed packages: torch and tokenizers ..."
  "$PY" -m pip install --upgrade torch tokenizers
fi

exec "$PY" chat.py "$@"
