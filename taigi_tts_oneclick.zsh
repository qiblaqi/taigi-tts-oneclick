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
export PYTORCH_ENABLE_MPS_FALLBACK="1"

"$PYTHON_BIN" -m pip install --upgrade pip >/dev/null

# Install all requirements if any key package is missing
if ! "$PYTHON_BIN" -c "from melo.api import TTS" >/dev/null 2>&1 \
   || ! "$PYTHON_BIN" -c "import mlx_audio" >/dev/null 2>&1 \
   || ! "$PYTHON_BIN" -c "import soundfile" >/dev/null 2>&1 \
   || ! "$PYTHON_BIN" -c "import spacy" >/dev/null 2>&1 \
   || ! "$PYTHON_BIN" -c "import mistral_common" >/dev/null 2>&1; then
  echo "Installing dependencies (this may take a few minutes on first run)..."
  
  # Install main requirements
  "$PYTHON_BIN" -m pip install -r "$REQUIREMENTS_FILE"
  
  # Install MeloTTS without its conflicting dependencies
  echo "Installing MeloTTS (without strict deps)..."
  "$PYTHON_BIN" -m pip install --no-deps "MeloTTS @ git+https://github.com/myshell-ai/MeloTTS.git"

  # Install MeloTTS runtime deps that --no-deps skipped
  echo "Installing MeloTTS runtime dependencies..."
  "$PYTHON_BIN" -m pip install torch torchaudio mecab-python3 unidic-lite pykakasi \
    fugashi g2p_en anyascii jamo cached_path ko_pron
fi

# MeCab dictionary for MeloTTS (only if unidic is installed)
PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if "$PYTHON_BIN" -c "import unidic" 2>/dev/null && [[ ! -f "$VENV_DIR/lib/python${PY_VER}/site-packages/unidic/dicdir/mecabrc" ]]; then
  echo "Preparing MeCab dictionary..."
  "$PYTHON_BIN" -m unidic download
fi

echo
echo "Multi-Model TTS -> AAC"
echo "Models: MeloTTS (MPS) | Kokoro 82M (MLX) | Qwen3-TTS 0.6B (MLX) | Qwen3-TTS 1.7B CV (MLX) | Voxtral 4B (MLX)"
echo "First run may take longer because models will be downloaded from Hugging Face."
echo

"$PYTHON_BIN" "$MAIN_PY"

