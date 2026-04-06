from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_SPEED = 1.0

# Cross-chunk silence padding (seconds) — prevents jarring transitions
CHUNK_SILENCE_SEC = 0.3

# HuggingFace cache directory
_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_model_path(repo_id: str) -> str:
    """Return a local path for the model if cached, otherwise return repo_id.

    Passing a local path to load_model() bypasses snapshot_download() entirely,
    avoiding re-download attempts for already-cached models.  Requires that
    config.json in the snapshot has a 'model_type' field (we patch Kokoro's
    config at first-run time via _ensure_kokoro_model_type)."""
    # Prefer HF cache snapshots (properly resolved LFS blobs)
    cache_name = "models--" + repo_id.replace("/", "--")
    cache_path = _HF_HUB / cache_name / "snapshots"
    if cache_path.is_dir():
        snapshots = sorted(cache_path.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in snapshots:
            if any(snap.glob("*.safetensors")):
                return str(snap)

    # Fallback: let load_model download from HuggingFace
    return repo_id


def _ensure_kokoro_model_type() -> None:
    """Kokoro's config.json is missing 'model_type', which prevents loading
    from a local path.  Patch it in the cached blob if needed."""
    import json
    cache_name = "models--mlx-community--Kokoro-82M-bf16"
    cache_path = _HF_HUB / cache_name / "snapshots"
    if not cache_path.is_dir():
        return
    for snap in cache_path.iterdir():
        config_file = snap / "config.json"
        if not config_file.exists():
            continue
        real_path = config_file.resolve()
        cfg = json.load(open(real_path))
        if cfg.get("model_type") != "kokoro":
            cfg["model_type"] = "kokoro"
            with open(real_path, "w") as f:
                json.dump(cfg, f, indent=2)


_ensure_kokoro_model_type()


# ---------------------------------------------------------------------------
# Model registry with voice options
# ---------------------------------------------------------------------------

MODELS = {
    "1": {
        "name": "MeloTTS-Chinese",
        "desc": "MyShell MeloTTS (PyTorch, MPS/CPU) — Mandarin Chinese",
        "backend": "melotts",
    },
    "2": {
        "name": "Kokoro-82M",
        "desc": "Kokoro 82M (MLX-Audio, Metal) — Chinese + English",
        "backend": "kokoro",
    },
    "3": {
        "name": "Qwen3-TTS-0.6B",
        "desc": "Qwen3-TTS 0.6B (MLX-Audio, Metal) — Chinese + English",
        "backend": "qwen3tts_cv_small",
    },
    "4": {
        "name": "Qwen3-TTS-1.7B",
        "desc": "Qwen3-TTS 1.7B (MLX-Audio, Metal) — Chinese + English",
        "backend": "qwen3tts_cv",
    },
    "5": {
        "name": "Voxtral-4B-TTS",
        "desc": "Voxtral 4B TTS (MLX-Audio, Metal) — Multilingual (no Chinese)",
        "backend": "voxtral",
    },
}

# Voice options per model (female voices marked with ⭐)
VOICES = {
    "1": {  # MeloTTS - Chinese only, single female voice
        "ZH": {"name": "Mandarin (Female)", "desc": "Standard Chinese female voice ⭐", "gender": "female"},
    },
    "2": {  # Kokoro - Chinese + English
        # Chinese voices (zf = zh-female, zm = zh-male)
        "zf_xiaobei": {"name": "Chinese - Xiaobei", "desc": "Chinese female voice ⭐", "gender": "female"},
        "zf_xiaoni": {"name": "Chinese - Xiaoni", "desc": "Chinese female voice ⭐", "gender": "female"},
        "zf_xiaoxiao": {"name": "Chinese - Xiaoxiao", "desc": "Chinese female voice ⭐", "gender": "female"},
        "zf_xiaoyi": {"name": "Chinese - Xiaoyi", "desc": "Chinese female voice ⭐", "gender": "female"},
        "zm_yunxi": {"name": "Chinese - Yunxi", "desc": "Chinese male voice"},
        "zm_yunxia": {"name": "Chinese - Yunxia", "desc": "Chinese male voice"},
        "zm_yunjian": {"name": "Chinese - Yunjian", "desc": "Chinese male voice"},
        "zm_yunyang": {"name": "Chinese - Yunyang", "desc": "Chinese male voice"},
        # English voices (af = en-female, am = en-male)
        "af_heart": {"name": "English - Heart", "desc": "American female voice ⭐", "gender": "female"},
        "af_bella": {"name": "English - Bella", "desc": "American female voice ⭐", "gender": "female"},
        "af_nicole": {"name": "English - Nicole", "desc": "American female voice ⭐", "gender": "female"},
        "af_sarah": {"name": "English - Sarah", "desc": "American female voice ⭐", "gender": "female"},
        "am_michael": {"name": "English - Michael", "desc": "American male voice"},
        "am_adam": {"name": "English - Adam", "desc": "American male voice"},
        "bf_emma": {"name": "English - Emma", "desc": "British female voice ⭐", "gender": "female"},
        "bm_george": {"name": "English - George", "desc": "British male voice"},
    },
    "3": {  # Qwen3-TTS 0.6B CustomVoice - female voices only
        "serena": {"name": "Serena", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "vivian": {"name": "Vivian", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "ono_anna": {"name": "Ono Anna", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "sohee": {"name": "Sohee", "desc": "Bilingual female voice ⭐", "gender": "female"},
    },
    "4": {  # Qwen3-TTS 1.7B CustomVoice - female voices only
        "serena": {"name": "Serena", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "vivian": {"name": "Vivian", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "ono_anna": {"name": "Ono Anna", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "sohee": {"name": "Sohee", "desc": "Bilingual female voice ⭐", "gender": "female"},
    },
    "5": {  # Voxtral - multilingual (no Chinese)
        "casual_female": {"name": "Casual Female", "desc": "Casual English female ⭐", "gender": "female"},
        "casual_male": {"name": "Casual Male", "desc": "Casual English male"},
        "neutral_female": {"name": "Neutral Female", "desc": "Neutral English female ⭐", "gender": "female"},
        "neutral_male": {"name": "Neutral Male", "desc": "Neutral English male"},
        "cheerful_female": {"name": "Cheerful Female", "desc": "Cheerful English female ⭐", "gender": "female"},
        "fr_female": {"name": "French Female", "desc": "French female ⭐", "gender": "female"},
        "fr_male": {"name": "French Male", "desc": "French male"},
        "de_female": {"name": "German Female", "desc": "German female ⭐", "gender": "female"},
        "de_male": {"name": "German Male", "desc": "German male"},
        "es_female": {"name": "Spanish Female", "desc": "Spanish female ⭐", "gender": "female"},
        "es_male": {"name": "Spanish Male", "desc": "Spanish male"},
        "it_female": {"name": "Italian Female", "desc": "Italian female ⭐", "gender": "female"},
        "it_male": {"name": "Italian Male", "desc": "Italian male"},
        "pt_female": {"name": "Portuguese Female", "desc": "Portuguese female ⭐", "gender": "female"},
        "pt_male": {"name": "Portuguese Male", "desc": "Portuguese male"},
    },
}


# ---------------------------------------------------------------------------
# Tone / style presets — each defines an instruction string (for Qwen3-TTS)
# and generation parameters for cross-chunk consistency.
# ---------------------------------------------------------------------------

# Shared generation kwargs that reduce randomness for uniform pacing across chunks.
# Lower temperature + repetition_penalty keep rhythm/pace consistent.
STABLE_GEN_KWARGS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.05,
}

# Tone presets for Qwen3-TTS CustomVoice models (3 & 4)
# "instruct" is the emotion/style instruction sent to the model each chunk.
TONES_QWEN3 = {
    "neutral": {
        "name": "Neutral",
        "desc": "Calm, even-paced reading voice",
        "instruct_zh": "用平稳自然的语气朗读，语速适中，情感平和。",
        "instruct_en": "Read in a calm, steady, natural tone with moderate pace.",
    },
    "warm": {
        "name": "Warm",
        "desc": "Friendly and gentle tone",
        "instruct_zh": "用温暖亲切的语气朗读，语速适中偏慢，声音柔和。",
        "instruct_en": "Read in a warm, friendly, and gentle tone with a moderately slow pace.",
    },
    "professional": {
        "name": "Professional",
        "desc": "Clear, authoritative narration",
        "instruct_zh": "用清晰专业的播音腔朗读，语速稳定，吐字清楚。",
        "instruct_en": "Read in a clear, professional broadcast voice with stable pacing.",
    },
    "storytelling": {
        "name": "Storytelling",
        "desc": "Engaging narrative with natural cadence",
        "instruct_zh": "用讲故事的方式朗读，语气自然生动，节奏舒缓。",
        "instruct_en": "Read like telling a story, with engaging yet steady cadence.",
    },
    "cheerful": {
        "name": "Cheerful",
        "desc": "Bright, upbeat energy",
        "instruct_zh": "用开朗愉快的语气朗读，声音明亮，节奏轻快但稳定。",
        "instruct_en": "Read in a cheerful, bright tone with upbeat but steady rhythm.",
    },
    "serious": {
        "name": "Serious",
        "desc": "Solemn, measured delivery",
        "instruct_zh": "用严肃庄重的语气朗读，语速偏慢，声音低沉稳重。",
        "instruct_en": "Read in a serious, solemn tone with slow, measured delivery.",
    },
}

# Tone presets for Kokoro model (2) — expressed as speed adjustments
# (Kokoro has no instruction control, but speed affects perceived tone)
TONES_KOKORO = {
    "neutral":       {"name": "Neutral",       "desc": "Standard reading pace",      "speed": 1.0},
    "slow_calm":     {"name": "Slow & Calm",   "desc": "Slower, relaxed pace",       "speed": 0.85},
    "brisk":         {"name": "Brisk",         "desc": "Slightly faster, energetic",  "speed": 1.15},
}

# MeloTTS (1) — speed-only control
TONES_MELOTTS = {
    "neutral":   {"name": "Neutral",   "desc": "Standard reading pace", "speed": 1.0},
    "slow_calm": {"name": "Slow & Calm", "desc": "Slower, relaxed pace", "speed": 0.85},
    "brisk":     {"name": "Brisk",     "desc": "Slightly faster, energetic", "speed": 1.15},
}

# Voxtral (5) — voice name already encodes style; add speed variants
TONES_VOXTRAL = {
    "neutral": {"name": "Neutral", "desc": "Standard pace", "speed": 1.0},
}

# Map model key → tone dict
TONES = {
    "1": TONES_MELOTTS,
    "2": TONES_KOKORO,
    "3": TONES_QWEN3,
    "4": TONES_QWEN3,
    "5": TONES_VOXTRAL,
}


# ---------------------------------------------------------------------------
# Text input helpers
# ---------------------------------------------------------------------------

TEXT_EXAMPLES = [
    "你好呀，我是趙祺的個人助理，小愛。",
    "歡迎使用語音合成系統，這是一個開源項目。",
    "今天天氣很好，適合出去散步。",
    "Hello, welcome to the text-to-speech system.",
    "人工智能技術正在快速發展，改變著我們的生活。",
]


def display_text_menu() -> None:
    print("\n" + "=" * 50)
    print("Select text source:")
    print("=" * 50)
    print("1. Select from examples")
    print("2. Enter text manually")
    print("3. Select file from directory")
    print("-" * 50)


def select_from_examples() -> str:
    print("\nExamples:")
    print("-" * 40)
    for i, text in enumerate(TEXT_EXAMPLES, 1):
        display = text if len(text) <= 40 else text[:37] + "..."
        print(f"  {i}. {display}")

    while True:
        try:
            choice = input(f"\nSelect (1-{len(TEXT_EXAMPLES)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(TEXT_EXAMPLES):
                selected = TEXT_EXAMPLES[idx]
                print(f"\nSelected: {selected}\n")
                return selected
            print(f"Enter a number between 1 and {len(TEXT_EXAMPLES)}")
        except ValueError:
            print("Enter a valid number")


def enter_text_manually() -> str:
    print("Enter text to synthesize.")
    print("Press Enter on an empty line to finish.\n")

    lines: list[str] = []
    while True:
        try:
            line = input("> " if not lines else "")
        except EOFError:
            break
        if line == "":
            break
        lines.append(line)

    text = "\n".join(lines).strip()
    if not text:
        raise SystemExit("No text entered. Abort.")
    return text


def select_file_from_directory() -> str:
    current_dir = Path.cwd()
    text_extensions = {".txt", ".md", ".json", ".yml", ".yaml", ".tsv"}
    files: list[Path] = []
    for ext in text_extensions:
        files.extend(current_dir.glob(f"*{ext}"))
    files = sorted(set(files), key=lambda p: p.name.lower())

    if not files:
        raise SystemExit("No text files found in current directory.")

    print(f"\nText files ({len(files)}):")
    print("-" * 40)
    for i, fp in enumerate(files, 1):
        print(f"  {i}. {fp.name}")

    while True:
        try:
            choice = input(f"\nSelect file (1-{len(files)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                fp = files[idx]
                try:
                    text = fp.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    text = fp.read_text(encoding="gbk")
                preview = text[:50] + "..." if len(text) > 50 else text
                print(f"\nRead: {fp.name}\nPreview: {preview}")
                return text.strip()
            print(f"Enter a number between 1 and {len(files)}")
        except ValueError:
            print("Enter a valid number")


def read_text() -> str:
    display_text_menu()
    while True:
        try:
            choice = input("Select option (1/2/3): ").strip()
            if choice == "1":
                return select_from_examples()
            elif choice == "2":
                return enter_text_manually()
            elif choice == "3":
                return select_file_from_directory()
            else:
                print("Enter 1, 2, or 3")
        except KeyboardInterrupt:
            print("\n\nCancelled.")
            raise SystemExit(0)


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    replacements = {
        "\uFF0C": ",", "\u3002": ".", "\uFF01": "!", "\uFF1F": "?",
        "\uFF1A": ":", "\uFF1B": ";", "\uFF08": "(", "\uFF09": ")",
        "\u300C": '"', "\u300D": '"', "\u300E": '"', "\u300F": '"',
        "\u3001": ",", "\uFF5E": " ",
    }
    for src, tgt in replacements.items():
        normalized = normalized.replace(src, tgt)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def contains_han_characters(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def split_text_into_chunks(text: str, max_chars: int = 200) -> list[str]:
    """Split long text into chunks at sentence boundaries.

    TTS models have token limits and silently truncate long inputs.
    This splits at Chinese/English sentence endings (。.！!？?) and
    falls back to comma/clause boundaries if sentences are too long.
    """
    if len(text) <= max_chars:
        return [text]

    # Split at sentence-ending punctuation (keep the punctuation with the sentence)
    sentence_pattern = re.compile(r'(?<=[。.！!？?\n])')
    raw_sentences = sentence_pattern.split(text)
    # Filter empty strings
    raw_sentences = [s for s in raw_sentences if s.strip()]

    # Further split long sentences at clause boundaries
    clause_pattern = re.compile(r'(?<=[,，;；:：、])')
    sentences = []
    for s in raw_sentences:
        if len(s) <= max_chars:
            sentences.append(s)
        else:
            parts = clause_pattern.split(s)
            parts = [p for p in parts if p.strip()]
            sentences.extend(parts if parts else [s])

    # Merge short sentences into chunks up to max_chars
    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current += sentence
    if current.strip():
        chunks.append(current.strip())

    return chunks


# ---------------------------------------------------------------------------
# AAC encoding
# ---------------------------------------------------------------------------

def encode_with_ffmpeg(wav_path: Path, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-c:a", "aac", "-b:a", "96k", str(out_path)],
        check=True,
    )


def _resample_wav_if_needed(wav_path: Path) -> Path:
    """Resample WAV to 44100 Hz if needed (afconvert AAC requires standard rates)."""
    import soundfile as sf
    import numpy as np

    data, sr = sf.read(str(wav_path))
    if sr in (44100, 48000):
        return wav_path

    new_len = int(len(data) * 44100 / sr)
    indices = np.linspace(0, len(data) - 1, new_len)
    if data.ndim == 1:
        resampled = np.interp(indices, np.arange(len(data)), data)
    else:
        resampled = np.column_stack(
            [np.interp(indices, np.arange(len(data)), data[:, c]) for c in range(data.shape[1])]
        )

    resampled_path = wav_path.with_stem(wav_path.stem + "_44100")
    sf.write(str(resampled_path), resampled, 44100)
    return resampled_path


def encode_with_afconvert(wav_path: Path, out_path: Path) -> None:
    src = _resample_wav_if_needed(wav_path)
    subprocess.run(
        ["afconvert", "-f", "m4af", "-d", "aac", "-b", "96000", str(src), str(out_path)],
        check=True,
    )
    if src != wav_path:
        src.unlink(missing_ok=True)


def encode_aac(wav_path: Path, out_path: Path) -> None:
    if shutil.which("ffmpeg"):
        encode_with_ffmpeg(wav_path, out_path)
        return
    if shutil.which("afconvert"):
        encode_with_afconvert(wav_path, out_path)
        return
    raise RuntimeError("Neither ffmpeg nor afconvert is available.")


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def select_model() -> dict:
    print("\n" + "=" * 50)
    print("Select TTS model:")
    print("=" * 50)
    for key, info in MODELS.items():
        print(f"  {key}. {info['desc']}")
    print("-" * 50)

    while True:
        choice = input("Select model (1/2/3): ").strip()
        if choice in MODELS:
            print(f"\nModel: {MODELS[choice]['name']}\n")
            return MODELS[choice]
        print("Enter 1, 2, or 3")


# ---------------------------------------------------------------------------
# Voice selection (NEW)
# ---------------------------------------------------------------------------

def select_voice(model_key: str, text: str) -> str:
    """Select voice for the model, with intelligent default based on text language."""
    voices = VOICES.get(model_key, {})
    
    if not voices:
        return None
    
    # Filter voices based on text language for Kokoro (model 2)
    if model_key == "2":
        # Separate Chinese and English voices
        chinese_voices = {k: v for k, v in voices.items() if k.startswith(('zf', 'zm'))}
        english_voices = {k: v for k, v in voices.items() if k.startswith(('af', 'am', 'bf', 'bm', 'ef', 'em'))}
        
        if contains_han_characters(text):
            available_voices = chinese_voices
            print(f"\nDetected Chinese text, showing Chinese voices...")
        else:
            available_voices = english_voices
            print(f"\nDetected English text, showing English voices...")
    else:
        available_voices = voices
    
    if not available_voices:
        return None

    # Auto-select if only one voice available
    if len(available_voices) == 1:
        voice_key, voice_info = next(iter(available_voices.items()))
        print(f"\nVoice: {voice_info['name']} ({voice_info['desc']})\n")
        return voice_key

    # Show voice selection menu
    print("\n" + "=" * 50)
    print("Select voice:")
    print("=" * 50)
    
    # Sort: female voices first, then alphabetically
    sorted_voices = sorted(
        available_voices.items(),
        key=lambda x: (0 if x[1].get("gender") == "female" else 1, x[1]["name"])
    )
    
    for i, (voice_key, voice_info) in enumerate(sorted_voices, 1):
        print(f"  {i}. {voice_info['name']} ({voice_info['desc']})")
    print("-" * 50)
    
    while True:
        choice = input("Select voice (Enter for default female): ").strip()
        
        if not choice:
            # Default to first female voice
            for voice_key, voice_info in sorted_voices:
                if voice_info.get("gender") == "female":
                    print(f"\nSelected: {voice_info['name']}\n")
                    return voice_key
            # Fallback to first available
            print(f"\nSelected: {sorted_voices[0][1]['name']}\n")
            return sorted_voices[0][0]
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(sorted_voices):
                voice_key = sorted_voices[idx][0]
                print(f"\nSelected: {sorted_voices[idx][1]['name']}\n")
                return voice_key
            print(f"Enter a number between 1 and {len(sorted_voices)}")
        except ValueError:
            print("Enter a valid number or press Enter for default")


def select_tone(model_key: str, text: str) -> dict:
    """Select tone/style preset for the chosen model.

    Returns a dict with keys that may include:
      - instruct (str): emotion/style instruction for Qwen3-TTS
      - speed (float): speed override for MeloTTS / Kokoro
      - gen_kwargs (dict): sampling parameters for cross-chunk consistency
    """
    tones = TONES.get(model_key, {})
    if not tones:
        return {"gen_kwargs": STABLE_GEN_KWARGS}

    # Auto-select if only one tone
    if len(tones) == 1:
        tone_key, tone_info = next(iter(tones.items()))
        print(f"\nTone: {tone_info['name']} ({tone_info['desc']})\n")
        return _build_tone_result(model_key, tone_info, text)

    print("\n" + "=" * 50)
    print("Select tone / style:")
    print("=" * 50)
    sorted_tones = list(tones.items())
    for i, (tk, tinfo) in enumerate(sorted_tones, 1):
        print(f"  {i}. {tinfo['name']} — {tinfo['desc']}")
    print("-" * 50)

    while True:
        choice = input("Select tone (Enter for Neutral): ").strip()
        if not choice:
            # Default to neutral
            for tk, tinfo in sorted_tones:
                if tk == "neutral":
                    print(f"\nTone: {tinfo['name']}\n")
                    return _build_tone_result(model_key, tinfo, text)
            print(f"\nTone: {sorted_tones[0][1]['name']}\n")
            return _build_tone_result(model_key, sorted_tones[0][1], text)

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(sorted_tones):
                tinfo = sorted_tones[idx][1]
                print(f"\nTone: {tinfo['name']}\n")
                return _build_tone_result(model_key, tinfo, text)
            print(f"Enter a number between 1 and {len(sorted_tones)}")
        except ValueError:
            print("Enter a valid number or press Enter for default")


def _build_tone_result(model_key: str, tone_info: dict, text: str) -> dict:
    """Build the tone result dict from a tone preset."""
    result: dict = {"gen_kwargs": dict(STABLE_GEN_KWARGS)}

    # Speed override (MeloTTS, Kokoro, Voxtral)
    if "speed" in tone_info:
        result["speed"] = tone_info["speed"]

    # Instruction string (Qwen3-TTS CustomVoice)
    if "instruct_zh" in tone_info:
        if contains_han_characters(text):
            result["instruct"] = tone_info["instruct_zh"]
        else:
            result["instruct"] = tone_info["instruct_en"]

    return result


# ---------------------------------------------------------------------------
# Backend: MeloTTS (PyTorch with MPS support)
# ---------------------------------------------------------------------------

def run_melotts(text: str, speed: float, voice: str, tone: dict | None = None) -> Path:
    import torch
    from melo.api import TTS

    tone = tone or {}
    effective_speed = tone.get("speed", speed)

    # Use MPS on Apple Silicon if available, otherwise CPU
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon MPS acceleration.")
    else:
        device = "cpu"
        print("Using CPU.")

    # Set environment variable to allow MPS fallback for unsupported ops
    import os
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    print("Loading MeloTTS model...")
    model = TTS(language="ZH", device=device)
    speaker_ids = dict(model.hps.data.spk2id)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"melotts_{timestamp}.wav"

    print(f"Synthesizing speech (speed={effective_speed:.2f})...")
    speaker_id = speaker_ids.get(voice, speaker_ids["ZH"])
    model.tts_to_file(text, speaker_id, str(wav_path), speed=effective_speed)
    return wav_path


# ---------------------------------------------------------------------------
# Backend: Kokoro via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def _patch_kokoro_zh_g2p(pipeline):
    """Work around mlx-audio bug where ZHG2P returns nested tuple ((ps, None), None)
    but KokoroPipeline.__call__ only unwraps one level, passing a tuple instead of
    a phoneme string to infer()."""
    original_g2p = pipeline.g2p

    class _WrappedG2P:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self, text):
            result = self._inner(text)
            if isinstance(result, tuple) and isinstance(result[0], tuple):
                return result[0][0]
            if isinstance(result, tuple):
                return result[0]
            return result

    pipeline.g2p = _WrappedG2P(original_g2p)


def run_kokoro(text: str, speed: float, voice: str, tone: dict | None = None) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    tone = tone or {}
    effective_speed = tone.get("speed", speed)

    print("Loading Kokoro model (MLX)...")
    model = load_model(_resolve_model_path("mlx-community/Kokoro-82M-bf16"))

    if voice.startswith(('z', 'zm', 'zf')):
        lang_code = "z"
    elif voice.startswith(('b', 'bf', 'bm')):
        lang_code = "b"
    else:
        lang_code = "a"

    # Patch the Chinese pipeline to fix nested-tuple g2p bug
    if lang_code == "z":
        pipeline = model._get_pipeline(lang_code)
        _patch_kokoro_zh_g2p(pipeline)

    print(f"Using voice: {voice} (lang_code: {lang_code}, speed={effective_speed:.2f})")

    import mlx.core as mx
    import numpy as np

    # Kokoro has a 510-phoneme limit. Chinese text expands ~3-4x to phonemes,
    # so we need much smaller chunks for Chinese to avoid truncation warnings.
    kokoro_max = 80 if lang_code == "z" else 200
    chunks = split_text_into_chunks(text, max_chars=kokoro_max)
    print(f"Synthesizing speech ({len(chunks)} chunk(s))...")

    all_audio = []
    sample_rate = 24000

    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"  Chunk {i}/{len(chunks)} ({len(chunk)} chars)")
        for result in model.generate(text=chunk, voice=voice, speed=effective_speed, lang_code=lang_code):
            if result.audio is not None:
                all_audio.append(result.audio)
            if hasattr(result, "sample_rate") and result.sample_rate:
                sample_rate = result.sample_rate
        # Add silence padding between chunks for uniform transitions
        if i < len(chunks) and sample_rate:
            silence = mx.zeros((int(sample_rate * CHUNK_SILENCE_SEC),))
            all_audio.append(silence)

    if not all_audio:
        raise RuntimeError("Kokoro returned no audio.")

    combined = mx.concatenate(all_audio) if len(all_audio) > 1 else all_audio[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"kokoro_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path

# ---------------------------------------------------------------------------
# Backend: Qwen3-TTS 0.6B CustomVoice via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_qwen3tts_cv_small(text: str, speed: float, voice: str, tone: dict | None = None) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    tone = tone or {}
    instruct = tone.get("instruct")
    gen_kwargs = tone.get("gen_kwargs", STABLE_GEN_KWARGS)

    print("Loading Qwen3-TTS 0.6B model (MLX)...")
    model = load_model(_resolve_model_path("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"))

    if contains_han_characters(text):
        lang_code = "chinese"
    else:
        lang_code = "english"

    print(f"Using voice: {voice}, Language: {lang_code}")
    if instruct:
        print(f"Instruction: {instruct}")

    import mlx.core as mx
    import numpy as np

    chunks = split_text_into_chunks(text, max_chars=200)
    print(f"Synthesizing speech ({len(chunks)} chunk(s))...")

    all_audio = []
    sample_rate = 24000

    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"  Chunk {i}/{len(chunks)} ({len(chunk)} chars)")
        # Pass instruct and stable gen_kwargs to every chunk for consistent tone
        gen_args = dict(text=chunk, voice=voice, speed=speed, lang_code=lang_code, **gen_kwargs)
        if instruct:
            gen_args["instruct"] = instruct
        for result in model.generate(**gen_args):
            if result.audio is not None:
                all_audio.append(result.audio)
            if hasattr(result, "sample_rate") and result.sample_rate:
                sample_rate = result.sample_rate
        # Silence padding between chunks
        if i < len(chunks) and sample_rate:
            silence = mx.zeros((int(sample_rate * CHUNK_SILENCE_SEC),))
            all_audio.append(silence)

    if not all_audio:
        raise RuntimeError("Qwen3-TTS 0.6B returned no audio.")

    combined = mx.concatenate(all_audio) if len(all_audio) > 1 else all_audio[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"qwen3tts_small_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path


# ---------------------------------------------------------------------------
# Backend: Qwen3-TTS 1.7B CustomVoice via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_qwen3tts_cv(text: str, speed: float, voice: str, tone: dict | None = None) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    tone = tone or {}
    instruct = tone.get("instruct")
    gen_kwargs = tone.get("gen_kwargs", STABLE_GEN_KWARGS)

    print("Loading Qwen3-TTS 1.7B model (MLX)...")
    model = load_model(_resolve_model_path("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"))

    if contains_han_characters(text):
        lang_code = "chinese"
    else:
        lang_code = "english"

    print(f"Using voice: {voice}, Language: {lang_code}")
    if instruct:
        print(f"Instruction: {instruct}")

    import mlx.core as mx
    import numpy as np

    chunks = split_text_into_chunks(text, max_chars=200)
    print(f"Synthesizing speech ({len(chunks)} chunk(s))...")

    all_audio = []
    sample_rate = 24000

    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"  Chunk {i}/{len(chunks)} ({len(chunk)} chars)")
        # Pass instruct and stable gen_kwargs to every chunk for consistent tone
        gen_args = dict(text=chunk, voice=voice, speed=speed, lang_code=lang_code, **gen_kwargs)
        if instruct:
            gen_args["instruct"] = instruct
        for result in model.generate(**gen_args):
            if result.audio is not None:
                all_audio.append(result.audio)
            if hasattr(result, "sample_rate") and result.sample_rate:
                sample_rate = result.sample_rate
        # Silence padding between chunks
        if i < len(chunks) and sample_rate:
            silence = mx.zeros((int(sample_rate * CHUNK_SILENCE_SEC),))
            all_audio.append(silence)

    if not all_audio:
        raise RuntimeError("Qwen3-TTS 1.7B returned no audio.")

    combined = mx.concatenate(all_audio) if len(all_audio) > 1 else all_audio[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"qwen3tts_cv_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path


# ---------------------------------------------------------------------------
# Backend: Voxtral 4B TTS via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_voxtral(text: str, speed: float, voice: str, tone: dict | None = None) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    print("Loading Voxtral 4B TTS model (MLX)...")
    model = load_model(_resolve_model_path("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit"))

    print(f"Using voice: {voice}")

    import mlx.core as mx
    import numpy as np

    chunks = split_text_into_chunks(text, max_chars=200)
    print(f"Synthesizing speech ({len(chunks)} chunk(s))...")

    all_audio = []
    sample_rate = 24000

    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            print(f"  Chunk {i}/{len(chunks)} ({len(chunk)} chars)")
        for result in model.generate(text=chunk, voice=voice):
            if result.audio is not None:
                all_audio.append(result.audio)
            if hasattr(result, "sample_rate") and result.sample_rate:
                sample_rate = result.sample_rate
        # Silence padding between chunks
        if i < len(chunks) and sample_rate:
            silence = mx.zeros((int(sample_rate * CHUNK_SILENCE_SEC),))
            all_audio.append(silence)

    if not all_audio:
        raise RuntimeError("Voxtral returned no audio.")

    combined = mx.concatenate(all_audio) if len(all_audio) > 1 else all_audio[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"voxtral_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

BACKENDS = {
    "melotts": run_melotts,
    "kokoro": run_kokoro,
    "qwen3tts_cv_small": run_qwen3tts_cv_small,
    "qwen3tts_cv": run_qwen3tts_cv,
    "voxtral": run_voxtral,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    # Step 1: Select model (need model_key for voice selection)
    print("\n" + "=" * 50)
    print("Select TTS model:")
    print("=" * 50)
    for key, info in MODELS.items():
        print(f"  {key}. {info['desc']}")
    print("-" * 50)

    model_keys = "/".join(MODELS.keys())
    while True:
        model_key = input(f"Select model ({model_keys}): ").strip()
        if model_key in MODELS:
            model_info = MODELS[model_key]
            print(f"\nModel: {model_info['name']}\n")
            break
        print(f"Enter {model_keys}")

    # Step 2: Read and normalize text (needed for language detection)
    text = normalize_text(read_text())

    # Step 3: Select voice (with intelligent filtering by language)
    selected_voice = select_voice(model_key, text)

    # Step 4: Select tone/style (voice + emotion/instruction combination)
    tone_settings = select_tone(model_key, text)

    # Step 5: Generate audio
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    backend_fn = BACKENDS[model_info["backend"]]
    effective_speed = tone_settings.get("speed", DEFAULT_SPEED)
    wav_path = backend_fn(text, effective_speed, selected_voice, tone=tone_settings)

    # Step 6: Encode to AAC
    aac_path = wav_path.with_suffix(".m4a")
    print("Encoding AAC...")
    encode_aac(wav_path, aac_path)
    wav_path.unlink(missing_ok=True)

    print(f"Done: {aac_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

