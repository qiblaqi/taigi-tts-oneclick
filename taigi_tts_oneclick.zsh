#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="${0:A:h}"
VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"
MAIN_PY="$SCRIPT_DIR/tts_to_aac.py"

if command -v python3.11 >/dev/null 2>&1; then
  BASE_PYTHON="$(command -v python3.11)"
elif command -v python3 >/dev/null 2>&1; then
  BASE_PYTHON="$(command -v python3)"
else
  echo "Error: python3.11 or python3 not found."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 && ! command -v afconvert >/dev/null 2>&1; then
  echo "Error: need ffmpeg or afconvert to encode AAC."
  exit 1
fi

if [[ -d "$VENV_DIR" && "$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != "3.11" ]]; then
  echo "Recreating virtual environment with Python 3.11..."
  rm -rf "$VENV_DIR"
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating virtual environment..."
  "$BASE_PYTHON" -m venv "$VENV_DIR"
fi

echo "Preparing Python dependencies..."
export MECAB_PATH="/opt/homebrew/bin/mecab"
export MECABRC="/opt/homebrew/etc/mecabrc"
export TOKENIZERS_PARALLELISM="false"
"$PYTHON_BIN" -m pip install --upgrade pip >/dev/null
if ! "$PYTHON_BIN" -c "from melo.api import TTS" >/dev/null 2>&1; then
  "$PYTHON_BIN" -m pip install -r "$REQUIREMENTS_FILE"
fi
if [[ ! -f "$VENV_DIR/lib/python3.11/site-packages/unidic/dicdir/mecabrc" ]]; then
  echo "Preparing MeCab dictionary..."
  "$PYTHON_BIN" -m unidic download
fi

echo
echo "Mandarin Chinese TTS -> AAC"
echo "Model: myshell-ai/MeloTTS-Chinese"
echo "First run may take longer because the model will be downloaded from Hugging Face."
echo

"$PYTHON_BIN" "$MAIN_PY"
