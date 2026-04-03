"""
End-to-end smoke test: run every model + voice combo non-interactively.
Verifies that each backend produces a valid .m4a file.
"""
from __future__ import annotations

import sys
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
from tts_to_aac import (
    MODELS, VOICES, BACKENDS, OUTPUT_DIR,
    normalize_text, contains_han_characters, encode_aac,
)

CHINESE_TEXT = normalize_text("你好呀，我是語音助理。")
ENGLISH_TEXT = normalize_text("Hello, welcome to the text-to-speech system.")

def test_backend(model_key: str, text: str, voice: str, label: str) -> bool:
    model_info = MODELS[model_key]
    backend_fn = BACKENDS[model_info["backend"]]

    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"  Model:  {model_info['name']} (key={model_key})")
    print(f"  Voice:  {voice}")
    print(f"  Text:   {text[:50]}...")
    print(f"{'='*60}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        wav_path = backend_fn(text, 1.0, voice)
    except Exception as e:
        print(f"  FAIL (generate): {e}")
        return False

    if not wav_path.exists():
        print(f"  FAIL: WAV not created at {wav_path}")
        return False

    wav_size = wav_path.stat().st_size
    print(f"  WAV: {wav_path.name} ({wav_size:,} bytes)")
    if wav_size < 1000:
        print(f"  FAIL: WAV too small ({wav_size} bytes), likely empty/corrupt")
        return False

    aac_path = wav_path.with_suffix(".m4a")
    try:
        encode_aac(wav_path, aac_path)
    except Exception as e:
        print(f"  FAIL (AAC encode): {e}")
        return False

    if not aac_path.exists():
        print(f"  FAIL: AAC not created")
        return False

    aac_size = aac_path.stat().st_size
    print(f"  AAC: {aac_path.name} ({aac_size:,} bytes)")
    if aac_size < 500:
        print(f"  FAIL: AAC too small ({aac_size} bytes)")
        return False

    wav_path.unlink(missing_ok=True)
    print(f"  PASS")
    return True


def main():
    results = []

    # --- Model 1: MeloTTS (Chinese only) ---
    results.append(test_backend("1", CHINESE_TEXT, "ZH", "MeloTTS / Chinese / ZH voice"))

    # --- Model 2: Kokoro (Chinese voices) ---
    results.append(test_backend("2", CHINESE_TEXT, "zf_xiaobei", "Kokoro / Chinese / zf_xiaobei"))
    results.append(test_backend("2", CHINESE_TEXT, "zh_yunxi",   "Kokoro / Chinese / zh_yunxi (male)"))
    results.append(test_backend("2", CHINESE_TEXT, "zh_yunxia",  "Kokoro / Chinese / zh_yunxia"))

    # --- Model 2: Kokoro (English voices) ---
    results.append(test_backend("2", ENGLISH_TEXT, "af_heart",    "Kokoro / English / af_heart"))
    results.append(test_backend("2", ENGLISH_TEXT, "am_michael",  "Kokoro / English / am_michael (male)"))
    results.append(test_backend("2", ENGLISH_TEXT, "ef_sarah",    "Kokoro / English / ef_sarah"))

    # --- Model 3: Qwen3-TTS (Chinese + English) ---
    results.append(test_backend("3", CHINESE_TEXT, "Chelsie", "Qwen3-TTS / Chinese / Chelsie"))
    results.append(test_backend("3", ENGLISH_TEXT, "Chelsie", "Qwen3-TTS / English / Chelsie"))

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"RESULTS: {sum(results)}/{len(results)} passed")
    print(f"{'='*60}")
    for i, ok in enumerate(results):
        print(f"  {'PASS' if ok else 'FAIL'} - test {i+1}")

    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
