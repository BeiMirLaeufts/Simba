#!/usr/bin/env bash
# Simba-Training starten (Linux). Doppelklick oder: bash trainer/start-training.sh
set -e
cd "$(dirname "$0")/.."
PY=""
for c in python3 python; do
  if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)'; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "FEHLER: Python 3.10 oder neuer fehlt. Installieren: sudo apt install python3 python3-venv  (oder https://www.python.org/downloads/)"
  read -p "Enter zum Schließen" _; exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  echo "FEHLER: git fehlt. Installieren: sudo apt install git  (oder https://git-scm.com/downloads)"
  read -p "Enter zum Schließen" _; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "Lege Python-Umgebung (.venv) an ..."
  $PY -m venv .venv || { echo "FEHLER: venv fehlt. sudo apt install python3-venv"; read -p "Enter" _; exit 1; }
fi
V=.venv/bin/python
if ! $V -c 'import torch' >/dev/null 2>&1; then
  if [ "$(uname)" = "Darwin" ]; then
    $V -m pip install torch
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA-Grafikkarte gefunden – installiere torch mit CUDA ..."
    $V -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  else
    echo "Keine NVIDIA-Grafikkarte – installiere torch für CPU ..."
    $V -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
fi
$V -m pip install -q --upgrade pip >/dev/null 2>&1 || true
[ -f requirements.txt ] && $V -m pip install -q -r requirements.txt
$V -m pip install -q -r trainer/requirements.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
$V -m trainer "$@" || true
read -p "Enter zum Schließen" _
