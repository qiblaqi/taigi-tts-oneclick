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
        "name": "Qwen3-TTS-0.6B-Base",
        "desc": "Qwen3-TTS 0.6B Base (MLX-Audio, Metal) — Chinese + English",
        "backend": "qwen3tts",
    },
    "4": {
        "name": "Qwen3-TTS-1.7B-CustomVoice",
        "desc": "Qwen3-TTS 1.7B CustomVoice (MLX-Audio, Metal) — Chinese + English",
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
    "3": {  # Qwen3-TTS Base - single default voice (speaker param unused by base model)
        "default": {"name": "Default", "desc": "Bilingual voice (Chinese + English)", "gender": "female"},
    },
    "4": {  # Qwen3-TTS CustomVoice - named speakers
        "serena": {"name": "Serena", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "vivian": {"name": "Vivian", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "ono_anna": {"name": "Ono Anna", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "sohee": {"name": "Sohee", "desc": "Bilingual female voice ⭐", "gender": "female"},
        "ryan": {"name": "Ryan", "desc": "Bilingual male voice"},
        "aiden": {"name": "Aiden", "desc": "Bilingual male voice"},
        "eric": {"name": "Eric", "desc": "Bilingual male voice"},
        "dylan": {"name": "Dylan", "desc": "Bilingual male voice"},
        "uncle_fu": {"name": "Uncle Fu", "desc": "Bilingual male voice"},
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


# ---------------------------------------------------------------------------
# Backend: MeloTTS (PyTorch with MPS support)
# ---------------------------------------------------------------------------

def run_melotts(text: str, speed: float, voice: str) -> Path:
    import torch
    from melo.api import TTS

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

    print("Synthesizing speech...")
    speaker_id = speaker_ids.get(voice, speaker_ids["ZH"])
    model.tts_to_file(text, speaker_id, str(wav_path), speed=speed)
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


def run_kokoro(text: str, speed: float, voice: str) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    print("Loading Kokoro model (MLX)...")
    model = load_model("mlx-community/Kokoro-82M-bf16")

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

    print(f"Using voice: {voice} (lang_code: {lang_code})")

    print("Synthesizing speech...")
    audio_chunks = []
    sample_rate = 24000

    for result in model.generate(text=text, voice=voice, speed=speed, lang_code=lang_code):
        if result.audio is not None:
            audio_chunks.append(result.audio)
        if hasattr(result, "sample_rate") and result.sample_rate:
            sample_rate = result.sample_rate

    if not audio_chunks:
        raise RuntimeError("Kokoro returned no audio.")

    import mlx.core as mx
    import numpy as np

    combined = mx.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"kokoro_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path

# ---------------------------------------------------------------------------
# Backend: Qwen3-TTS via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_qwen3tts(text: str, speed: float, voice: str) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    print("Loading Qwen3-TTS model (MLX)...")
    model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16")

    if contains_han_characters(text):
        lang_code = "chinese"
    else:
        lang_code = "english"

    print(f"Language: {lang_code}")

    print("Synthesizing speech...")
    audio_chunks = []
    sample_rate = 24000

    # Base model ignores voice/speaker param — pass None
    for result in model.generate(text=text, voice=None, speed=speed, lang_code=lang_code):
        if result.audio is not None:
            audio_chunks.append(result.audio)
        if hasattr(result, "sample_rate") and result.sample_rate:
            sample_rate = result.sample_rate

    if not audio_chunks:
        raise RuntimeError("Qwen3-TTS returned no audio.")

    import mlx.core as mx
    import numpy as np

    combined = mx.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"qwen3tts_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path


# ---------------------------------------------------------------------------
# Backend: Qwen3-TTS CustomVoice via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_qwen3tts_cv(text: str, speed: float, voice: str) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    print("Loading Qwen3-TTS 1.7B CustomVoice model (MLX)...")
    model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")

    if contains_han_characters(text):
        lang_code = "chinese"
    else:
        lang_code = "english"

    print(f"Using voice: {voice}, Language: {lang_code}")

    print("Synthesizing speech...")
    audio_chunks = []
    sample_rate = 24000

    for result in model.generate(text=text, voice=voice, speed=speed, lang_code=lang_code):
        if result.audio is not None:
            audio_chunks.append(result.audio)
        if hasattr(result, "sample_rate") and result.sample_rate:
            sample_rate = result.sample_rate

    if not audio_chunks:
        raise RuntimeError("Qwen3-TTS CustomVoice returned no audio.")

    import mlx.core as mx
    import numpy as np

    combined = mx.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]
    audio_np = np.array(combined, dtype=np.float32) if isinstance(combined, mx.array) else np.asarray(combined, dtype=np.float32)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"qwen3tts_cv_{timestamp}.wav"
    sf.write(str(wav_path), audio_np, sample_rate)
    return wav_path


# ---------------------------------------------------------------------------
# Backend: Voxtral 4B TTS via mlx-audio (MLX / Metal)
# ---------------------------------------------------------------------------

def run_voxtral(text: str, speed: float, voice: str) -> Path:
    import soundfile as sf
    from mlx_audio.tts.utils import load_model

    print("Loading Voxtral 4B TTS model (MLX)...")
    model = load_model("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")

    print(f"Using voice: {voice}")

    print("Synthesizing speech...")
    audio_chunks = []
    sample_rate = 24000

    for result in model.generate(text=text, voice=voice):
        if result.audio is not None:
            audio_chunks.append(result.audio)
        if hasattr(result, "sample_rate") and result.sample_rate:
            sample_rate = result.sample_rate

    if not audio_chunks:
        raise RuntimeError("Voxtral returned no audio.")

    import mlx.core as mx
    import numpy as np

    combined = mx.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]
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
    "qwen3tts": run_qwen3tts,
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

    # Step 4: Generate audio
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    backend_fn = BACKENDS[model_info["backend"]]
    wav_path = backend_fn(text, DEFAULT_SPEED, selected_voice)

    # Step 5: Encode to AAC
    aac_path = wav_path.with_suffix(".m4a")
    print("Encoding AAC...")
    encode_aac(wav_path, aac_path)
    wav_path.unlink(missing_ok=True)

    print(f"Done: {aac_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

