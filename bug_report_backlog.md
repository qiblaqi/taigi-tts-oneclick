# Bug Report Backlog

Comprehensive record of all bugs discovered and fixed during multi-model TTS pipeline development (2026-04-04 — 2026-04-05).

---

## BUG-001: MeloTTS crash on speaker ID lookup

**Severity:** Critical (crash)
**Model:** Model 1 - MeloTTS-Chinese
**Symptom:** `AttributeError: 'HParams' object has no attribute 'get'`

**Root cause:** The MeloTTS API returns `model.hps.data.spk2id` as an `HParams` object (a custom class), not a Python `dict`. It prints like a dict (`{'ZH': 1}`) but does not support `.get()`.

**Where it failed:**
```python
# tts_to_aac.py, run_melotts()
speaker_ids = model.hps.data.spk2id          # HParams, not dict
speaker_id = speaker_ids.get(voice, ...)      # AttributeError
```

**Fix:** Convert to a real dict before use:
```python
speaker_ids = dict(model.hps.data.spk2id)    # now supports .get()
```

---

## BUG-002: Kokoro Chinese produces 0.53s silent/garbage audio

**Severity:** Critical (broken output)
**Model:** Model 2 - Kokoro 82M
**Symptom:** Chinese text generates a ~0.53 second audio file (~6KB AAC) with no audible speech. Max amplitude ~0.13 (mostly noise). English voices work fine.

**Root cause:** Bug in `mlx-audio`'s Kokoro Chinese g2p pipeline (`ZHG2P`). The g2p function returns a nested tuple `((phonemes, None), None)` but `KokoroPipeline.__call__` only unwraps one level, passing a `(phonemes, None)` tuple to `infer()` instead of the phoneme string. This causes the model to receive garbage input and produce near-silent output.

**Reproduction:**
```python
from mlx_audio.tts.utils import load_model
model = load_model("mlx-community/Kokoro-82M-bf16")
# Chinese text -> 0.53s garbage
for r in model.generate(text="你好呀", voice="zf_xiaobei", lang_code="z"):
    print(r.audio.shape)  # (12600,) = 0.53s at 24kHz
```

**Fix:** Monkey-patch the g2p pipeline to unwrap the nested tuple:
```python
def _patch_kokoro_zh_g2p(pipeline):
    original_g2p = pipeline.g2p
    class _WrappedG2P:
        def __init__(self, inner):
            self._inner = inner
        def __call__(self, text):
            result = self._inner(text)
            if isinstance(result, tuple) and isinstance(result[0], tuple):
                return result[0][0]   # unwrap ((phonemes, None), None)
            if isinstance(result, tuple):
                return result[0]      # unwrap (phonemes, None)
            return result
    pipeline.g2p = _WrappedG2P(original_g2p)
```

**Note:** This is an upstream bug in `mlx-audio`. The patch is applied at runtime before generating Chinese audio.

---

## BUG-003: Kokoro voice IDs incorrect (voices not found / wrong language)

**Severity:** High (wrong voice or crash)
**Model:** Model 2 - Kokoro 82M
**Symptom:** Original code used voice IDs like `zh_yunxi`, `ef_daniel`, `am_adriana` which do not exist in the Kokoro model. The model either falls back to a default voice or fails silently.

**Root cause:** The Kokoro voice naming convention uses a two-letter prefix:
- `zf_` = Chinese female, `zm_` = Chinese male
- `af_` = American English female, `am_` = American English male
- `bf_` = British English female, `bm_` = British English male

The original code used wrong prefixes (`zh_`, `ef_`) and non-existent voice names (`am_adriana`, `af_kennedy`).

**Original (broken):**
```python
VOICES = {
    "2": {
        "zh_yunxi": ...,       # wrong prefix, should be zm_yunxi
        "zh_yunxia": ...,      # wrong prefix, should be zm_yunxia
        "af_kennedy": ...,     # does not exist
        "am_adriana": ...,     # does not exist
        "ef_daniel": ...,      # wrong prefix
        "ef_sarah": ...,       # wrong prefix
    }
}
```

**Fix:** Corrected all voice IDs to match the actual Kokoro model voices and added missing voices:
```python
VOICES = {
    "2": {
        "zf_xiaobei": ..., "zf_xiaoni": ..., "zf_xiaoxiao": ..., "zf_xiaoyi": ...,
        "zm_yunxi": ..., "zm_yunxia": ..., "zm_yunjian": ..., "zm_yunyang": ...,
        "af_heart": ..., "af_bella": ..., "af_nicole": ..., "af_sarah": ...,
        "am_michael": ..., "am_adam": ...,
        "bf_emma": ..., "bm_george": ...,
    }
}
```

The voice filtering logic also needed updating to match the new prefixes:
```python
# Before (broken):
chinese_voices = {k: v for k, v in voices.items() if k.startswith(('z', 'zh'))}
# After (fixed):
chinese_voices = {k: v for k, v in voices.items() if k.startswith(('zf', 'zm'))}
```

---

## BUG-004: Kokoro lang_code routing missing British English

**Severity:** Medium (wrong accent)
**Model:** Model 2 - Kokoro 82M
**Symptom:** British voices (`bf_emma`, `bm_george`) were routed through the American English pipeline (`lang_code="a"`) instead of British (`lang_code="b"`).

**Root cause:** The lang_code detection only checked for Chinese (`z`) and defaulted everything else to American English (`a`).

**Original (broken):**
```python
if voice.startswith(('z', 'zh')):
    lang_code = "z"
else:
    lang_code = "a"   # British voices incorrectly sent here
```

**Fix:**
```python
if voice.startswith(('z', 'zm', 'zf')):
    lang_code = "z"
elif voice.startswith(('b', 'bf', 'bm')):
    lang_code = "b"
else:
    lang_code = "a"
```

---

## BUG-005: Qwen3-TTS Base model uses wrong language codes

**Severity:** Critical (crash or no audio)
**Model:** Model 3 (originally) - Qwen3-TTS 0.6B Base
**Symptom:** Model fails to generate or produces incorrect output.

**Root cause:** The Qwen3-TTS model expects language codes `"chinese"` and `"english"` (full words), but the code passed `"zh"` and `"en"`.

**Original (broken):**
```python
if contains_han_characters(text):
    lang_code = "zh"    # wrong
else:
    lang_code = "en"    # wrong
```

**Fix:**
```python
if contains_han_characters(text):
    lang_code = "chinese"
else:
    lang_code = "english"
```

---

## BUG-006: Qwen3-TTS Base model produces male voice with no speaker selection

**Severity:** Medium (user preference)
**Model:** Model 3 (originally) - Qwen3-TTS 0.6B Base
**Symptom:** The Base model produces a male-sounding voice. There is no speaker selection (`spk_id: {}`, `get_supported_speakers(): []`), so the voice cannot be changed.

**Root cause:** The `Qwen3-TTS-12Hz-0.6B-Base-bf16` model is a fixed single-speaker model with a male voice. It has no speaker embedding support.

**Fix:** Replaced the Base model with the CustomVoice variant (`Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`) which supports named speakers including female voices (serena, vivian, ono_anna, sohee). Male voices were removed from the voice list per user requirement.

---

## BUG-007: Qwen3-TTS Base model ignores voice parameter

**Severity:** Medium (no effect)
**Model:** Model 3 (originally) - Qwen3-TTS 0.6B Base
**Symptom:** Passing `voice="Chelsie"` (from original code) to the Base model has no effect. The voice name `"Chelsie"` does not exist in the Base model's speaker list.

**Root cause:** The original code listed `"Chelsie"` as a voice for model 3 (Base), but the Base model has an empty `spk_id` dict. The `"Chelsie"` speaker only exists in different Qwen3-TTS variants.

**Fix:** Switched to CustomVoice model and passed `voice=None` for Base, or used actual speaker names (`serena`, `vivian`, etc.) for CustomVoice.

---

## BUG-008: afconvert fails on non-standard sample rates

**Severity:** High (crash during AAC encoding)
**Model:** All MLX models (Kokoro, Qwen3-TTS, Voxtral)
**Symptom:** macOS `afconvert` fails when encoding WAV files with sample rates like 24000 Hz, which is the native output rate of MLX-Audio models.

**Root cause:** `afconvert` only supports standard AAC sample rates (44100, 48000 Hz). MLX-Audio models output at 24000 Hz. `ffmpeg` handles resampling automatically, but `afconvert` does not.

**Fix:** Added `_resample_wav_if_needed()` that resamples to 44100 Hz before passing to `afconvert`:
```python
def _resample_wav_if_needed(wav_path: Path) -> Path:
    data, sr = sf.read(str(wav_path))
    if sr in (44100, 48000):
        return wav_path
    # Linear interpolation resample to 44100 Hz
    new_len = int(len(data) * 44100 / sr)
    indices = np.linspace(0, len(data) - 1, new_len)
    resampled = np.interp(indices, np.arange(len(data)), data)
    resampled_path = wav_path.with_stem(wav_path.stem + "_44100")
    sf.write(str(resampled_path), resampled, 44100)
    return resampled_path
```

---

## BUG-009: HuggingFace cache re-downloads models that are already cached

**Severity:** High (blocks usage without internet / slow)
**Model:** All MLX models
**Symptom:** Even after models are fully downloaded (via `git clone` or `huggingface-cli`), `load_model("mlx-community/...")` triggers a fresh download attempt via `snapshot_download()`, showing progress bars like `Downloading: 0%|  | 1.10M/3.08G`.

**Root cause:** `mlx-audio`'s `load_model()` calls `huggingface_hub.snapshot_download()` with the repo ID. This function validates cached files by checking SHA-256 hashes against the HF API. Two failure modes:

1. **Git clones** placed in `~/.cache/huggingface/hub/<bare-name>/` are not in the standard HF cache format (`models--org--name/snapshots/<hash>/`), so `snapshot_download` doesn't recognize them.
2. **Incomplete HF cache entries** where large `.safetensors` blobs were partially downloaded get re-validated and trigger re-download.

**Fix:** Added `_resolve_model_path()` that resolves models to local paths before calling `load_model()`, bypassing `snapshot_download()` entirely:
```python
def _resolve_model_path(repo_id: str) -> str:
    # 1. Check standard HF cache (preferred - has resolved LFS blobs)
    cache_name = "models--" + repo_id.replace("/", "--")
    cache_path = _HF_HUB / cache_name / "snapshots"
    # ... find snapshot with .safetensors files

    # 2. Fallback to git clone
    bare_name = repo_id.split("/")[-1]
    clone_path = _HF_HUB / bare_name
    # ... check for .safetensors files

    # 3. Fallback: let load_model download
    return repo_id
```

**Important:** HF cache snapshots are preferred over git clones because git clones may contain unresolved LFS pointers (see BUG-010).

---

## BUG-010: Git-cloned models have unresolved LFS pointers for speech tokenizer

**Severity:** Critical (crash)
**Model:** Model 4 - Qwen3-TTS 1.7B CustomVoice (git clone)
**Symptom:** `RuntimeError: [load_safetensors] Invalid json header length file .../speech_tokenizer/model.safetensors`

**Root cause:** When cloning a HuggingFace repo with `git clone`, large files managed by Git LFS are replaced with 134-byte pointer files instead of the actual data. The `speech_tokenizer/model.safetensors` (682 MB) was such a pointer:

```
$ ls -la speech_tokenizer/model.safetensors
-rw-r--r--  134 Apr  4 10:02 model.safetensors   # LFS pointer, not real data

$ cat speech_tokenizer/model.safetensors
version https://git-lfs.github.com/spec/v1
oid sha256:836b7b357f5ea43e...
size 682293092
```

The main `model.safetensors` (2.39 GB) was properly downloaded by LFS, but the subdirectory file was not.

**Fix:** In `_resolve_model_path()`, prioritize the HF cache snapshot over git clones. The HF cache properly resolves all LFS pointers via blob symlinks:
```
# HF cache (correct):
speech_tokenizer/model.safetensors -> ../../../blobs/836b7b35...  (682 MB real data)

# Git clone (broken):
speech_tokenizer/model.safetensors  (134 bytes LFS pointer)
```

---

## BUG-011: Model selection prompt hardcoded for 3 models

**Severity:** Low (UI)
**Model:** N/A (main menu)
**Symptom:** After adding models 4 and 5, the prompt still said `Select model (1/2/3)` and the error message said `Enter 1, 2, or 3`.

**Fix:** Made the prompt dynamic:
```python
model_keys = "/".join(MODELS.keys())  # "1/2/3/4/5"
model_key = input(f"Select model ({model_keys}): ").strip()
```

---

## BUG-012: Long text silently truncated by TTS models

**Severity:** Critical (data loss — most of the text is not synthesized)
**Model:** All MLX models (Kokoro, Qwen3-TTS 0.6B/1.7B, Voxtral)
**Symptom:** A 29,530-character Chinese text file (`sample1.txt`) produced only 5 minutes 27 seconds of audio instead of the expected ~2 hours. The TTS model silently truncates input beyond its internal token limit.

**Root cause:** All MLX-Audio TTS models have internal token/sequence length limits. When given text exceeding this limit, they silently truncate without warning. For example, Qwen3-TTS 1.7B synthesized roughly 1,300 characters of a 29,530-character input, discarding ~96% of the text.

**Reproduction:**
```python
# 29,530 chars -> only 5:27 of audio (should be ~2 hours)
model.generate(text=long_text, voice="serena", lang_code="chinese")
```

**Fix:** Added `split_text_into_chunks()` that splits long text at sentence boundaries (。.！!？?) with fallback to clause boundaries (,，;；:：), then generates audio for each chunk individually and concatenates:
```python
def split_text_into_chunks(text: str, max_chars: int = 200) -> list[str]:
    # Split at sentence endings, then merge short sentences into ≤200 char chunks
    sentence_pattern = re.compile(r'(?<=[。.！!？?\n])')
    ...

# In each backend:
chunks = split_text_into_chunks(text, max_chars=200)
for i, chunk in enumerate(chunks, 1):
    for result in model.generate(text=chunk, ...):
        all_audio.append(result.audio)
# Concatenate all chunks into single WAV
```

**Result:** 29,530 chars -> 166 chunks -> ~2 hours of continuous audio. MeloTTS was not affected as it handles sentence splitting internally.

---

## BUG-013: Kokoro config.json missing model_type field (local path loading fails)

**Severity:** High (crash when loading from local path)
**Model:** Model 2 - Kokoro 82M
**Symptom:** `ValueError: Model type a71e4d38b236d968966a2002c4c895dbd12b1c3c not supported for tts` when loading from a local HF cache snapshot path.

**Root cause:** `mlx-audio`'s `base_load_model()` reads `config["model_type"]` to determine which model architecture to load. When given a local directory path instead of a HuggingFace repo ID, it falls back to using the directory name as the model type. For HF cache snapshots, the directory name is a SHA hash (e.g., `a71e4d38b236d968966a2002c4c895dbd12b1c3c`), which is not a valid model type.

All other models (Qwen3-TTS, Voxtral) have `"model_type"` in their `config.json`. Kokoro's config.json is the only one missing it — when loaded via repo ID, `mlx-audio` infers the type from the repo name instead.

**Fix:** Added `_ensure_kokoro_model_type()` that runs at import time and patches the `"model_type": "kokoro"` field into Kokoro's cached `config.json` blob:
```python
def _ensure_kokoro_model_type() -> None:
    cache_path = _HF_HUB / "models--mlx-community--Kokoro-82M-bf16" / "snapshots"
    for snap in cache_path.iterdir():
        config_file = snap / "config.json"
        cfg = json.load(open(config_file.resolve()))
        if cfg.get("model_type") != "kokoro":
            cfg["model_type"] = "kokoro"
            json.dump(cfg, open(config_file.resolve(), "w"), indent=2)

_ensure_kokoro_model_type()  # runs once at import
```

---

## BUG-014: HF_HUB_OFFLINE=1 approach unreliable for preventing re-downloads

**Severity:** High (still triggers downloads via zsh script)
**Model:** All MLX models
**Symptom:** Setting `os.environ["HF_HUB_OFFLINE"] = "1"` inside `_resolve_model_path()` and returning the repo ID worked when running `python tts_to_aac.py` directly but still triggered re-downloads when running via `./taigi_tts_oneclick.zsh`.

**Root cause:** The `HF_HUB_OFFLINE` environment variable approach was fragile. `huggingface_hub`'s `snapshot_download()` validates cached files by comparing SHA-256 hashes against its internal metadata. Files obtained via `git clone` and symlinked into the cache had valid content but mismatched metadata. The offline flag prevented API calls but not local hash re-validation, which could still trigger download attempts for files it considered incomplete.

**Fix:** Replaced the `HF_HUB_OFFLINE` approach with direct local path resolution. `_resolve_model_path()` now returns the actual snapshot directory path (e.g., `/Users/.../.cache/huggingface/hub/models--mlx-community--Kokoro-82M-bf16/snapshots/<hash>/`), which bypasses `snapshot_download()` entirely. Combined with BUG-013 fix (ensuring all models have `model_type` in config), `load_model()` can load directly from the local path without any network calls.

```python
def _resolve_model_path(repo_id: str) -> str:
    # Return local snapshot path — bypasses snapshot_download entirely
    cache_name = "models--" + repo_id.replace("/", "--")
    cache_path = _HF_HUB / cache_name / "snapshots"
    if cache_path.is_dir():
        for snap in sorted(cache_path.iterdir(), ...):
            if any(snap.glob("*.safetensors")):
                return str(snap)   # local path, no network
    return repo_id                 # fallback: download
```

---

## BUG-015: Long text output has inconsistent tone, rhythm, and pace across chunks

**Severity:** Medium (audio quality / user experience)
**Model:** All MLX models (Kokoro, Qwen3-TTS 0.6B/1.7B, Voxtral)
**Symptom:** When generating audio from long text (split into multiple chunks), each chunk is synthesized independently. This causes audible shifts in:
- **Tone/emotion**: Each chunk may have a different emotional quality (e.g., one chunk sounds cheerful, the next sounds flat)
- **Speech pace**: Some chunks are noticeably faster or slower than others
- **Rhythm**: Cadence and prosody vary between chunks, making the output sound like a patchwork of different recordings
- **Transitions**: Hard concatenation between chunks creates jarring audio artifacts (no natural pause)

**Root cause:** Each chunk was generated with default (high-randomness) sampling parameters. The model's autoregressive nature means different random seeds produce different pacing, energy, and prosody per chunk. Additionally, there was no pause between chunks and no mechanism to instruct the model to maintain a consistent style.

**Reproduction:**
```python
# Before fix: each chunk uses default temperature=0.9, no instruction
chunks = split_text_into_chunks(long_text, max_chars=200)
for chunk in chunks:
    model.generate(text=chunk, voice="serena", lang_code="chinese")
    # Each chunk independently samples -> inconsistent tone/pace
```

**Fix (multi-part):**

1. **Tone instruction system** — For Qwen3-TTS CustomVoice models (3 & 4), added 6 tone presets (Neutral, Warm, Professional, Storytelling, Cheerful, Serious) that pass the same `instruct` string to every chunk. The instruction explicitly describes the desired pace, emotion, and delivery style:
```python
TONES_QWEN3 = {
    "neutral": {
        "instruct_zh": "用平稳自然的语气朗读，语速适中，情感平和。",
        "instruct_en": "Read in a calm, steady, natural tone with moderate pace.",
    },
    # ... 5 more presets
}
# Same instruct applied to every chunk:
for chunk in chunks:
    model.generate(text=chunk, voice=voice, instruct=instruct, **gen_kwargs)
```

2. **Stable generation parameters** — Reduced sampling randomness with consistent kwargs across all chunks:
```python
STABLE_GEN_KWARGS = {
    "temperature": 0.7,    # lower = more deterministic pacing
    "top_p": 0.9,          # slightly constrained nucleus sampling
    "top_k": 50,           # standard top-k
    "repetition_penalty": 1.05,  # prevents degenerate repetition
}
```

3. **Cross-chunk silence padding** — Added 0.3s of silence between chunks to create natural breathing pauses instead of hard audio cuts:
```python
CHUNK_SILENCE_SEC = 0.3
# After each chunk (except last):
silence = mx.zeros((int(sample_rate * CHUNK_SILENCE_SEC),))
all_audio.append(silence)
```

4. **Speed-based tone control** — For models without instruction support (MeloTTS, Kokoro), added speed-based presets (Neutral=1.0x, Slow & Calm=0.85x, Brisk=1.15x) applied uniformly to all chunks.

**Result:** Long text output now has uniform tone, stable rhythm, and natural transitions between chunks across all 5 models.

---

---

## BUG-016: Kokoro Chinese chunks still truncated at 510-phoneme limit

**Severity:** High (audio data loss — words cut off within chunks)
**Model:** Model 2 - Kokoro 82M
**Symptom:** With 200-character chunks, the Kokoro model logs `WARNING: Truncating len(ps) == 721 > 510` for nearly every Chinese chunk. The phoneme sequence is hard-truncated at 510, cutting words mid-sentence within each chunk. The resulting audio is missing the tail end of most chunks.

**Root cause:** Chinese text expands 3-4x when converted to phonemes (via `ZHG2P`). A 200-character Chinese chunk produces ~600-720 phonemes, far exceeding Kokoro's 510-phoneme internal limit. English text has roughly 1:2 char-to-phoneme expansion, so 200 chars is fine for English.

The 200-character chunk size was designed for Qwen3-TTS (which has a 4096-token limit), not Kokoro. All models were sharing the same `max_chars=200`.

**Reproduction:**
```
Chunk 1/166 (165 chars)
WARNING: Truncating len(ps) == 562 > 510   # ~30 chars lost
Chunk 3/166 (189 chars)
WARNING: Truncating len(ps) == 721 > 510   # ~80 chars lost
Chunk 9/166 (189 chars)
WARNING: Truncating len(ps) == 696 > 510   # ~70 chars lost
```

**Fix:** Use per-model, per-language chunk sizes. For Kokoro Chinese, reduce to 80 characters (80 chars * ~3.5x = ~280 phonemes, safely under 510):
```python
# In run_kokoro():
kokoro_max = 80 if lang_code == "z" else 200
chunks = split_text_into_chunks(text, max_chars=kokoro_max)
```

**Result:** 29,530 chars -> ~420 chunks (was 166). Zero truncation warnings. All text fully synthesized.

---

## Summary

| Bug | Model | Severity | Category |
|-----|-------|----------|----------|
| BUG-001 | MeloTTS | Critical | API type mismatch |
| BUG-002 | Kokoro | Critical | Upstream mlx-audio g2p bug |
| BUG-003 | Kokoro | High | Wrong voice IDs |
| BUG-004 | Kokoro | Medium | Missing lang_code routing |
| BUG-005 | Qwen3-TTS | Critical | Wrong language codes |
| BUG-006 | Qwen3-TTS Base | Medium | No female voice available |
| BUG-007 | Qwen3-TTS Base | Medium | Non-existent speaker name |
| BUG-008 | All MLX models | High | afconvert sample rate |
| BUG-009 | All MLX models | High | HF cache re-download |
| BUG-010 | Qwen3-TTS 1.7B | Critical | Git LFS pointer not resolved |
| BUG-011 | N/A | Low | Hardcoded UI prompt |
| BUG-012 | All MLX models | Critical | Long text silently truncated |
| BUG-013 | Kokoro | High | Missing model_type in config |
| BUG-014 | All MLX models | High | HF_HUB_OFFLINE unreliable |
| BUG-015 | All MLX models | Medium | Inconsistent tone/pace across chunks |
| BUG-016 | Kokoro | High | Chinese chunks exceed 510-phoneme limit |
