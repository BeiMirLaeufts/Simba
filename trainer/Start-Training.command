#!/usr/bin/env bash
# Simba-Training starten (macOS, Doppelklick im Finder).
cd "$(dirname "$0")"
if ! command -v git >/dev/null 2>&1 || ! git --version >/dev/null 2>&1; then
  echo "FEHLER: git fehlt. Installieren mit: xcode-select --install  (oder https://git-scm.com/download/mac)"
  read -p "Enter zum Schließen" _; exit 1
fi
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)'; then
  echo "FEHLER: Python 3.10 oder neuer fehlt. Download: https://www.python.org/downloads/macos/"
  read -p "Enter zum Schließen" _; exit 1
fi
exec bash ./start-training.sh "$@"
