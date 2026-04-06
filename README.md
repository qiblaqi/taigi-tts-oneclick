# Multi-Model TTS One-Click Script

A one-click `zsh` script that:

- lets you choose from 5 TTS models with multiple voice options
- select a tone/style preset per model (emotion instructions, pacing)
- prompts you for text in Terminal (examples, manual input, or file)
- handles long text automatically (splits into chunks at sentence boundaries)
- maintains consistent tone, rhythm, and speech pace across chunks
- generates speech and encodes the output as AAC `.m4a`

## Models

| # | Model | Backend | Languages | Voices | Tones |
|---|-------|---------|-----------|--------|-------|
| 1 | MeloTTS-Chinese | PyTorch (MPS/CPU) | Mandarin Chinese | 1 female | 3 (speed-based) |
| 2 | Kokoro 82M | MLX-Audio (Metal) | Chinese + English | 16 (8 CN, 8 EN) | 3 (speed-based) |
| 3 | Qwen3-TTS 0.6B CV | MLX-Audio (Metal) | Chinese + English | 4 female | 6 (instruction-based) |
| 4 | Qwen3-TTS 1.7B CV | MLX-Audio (Metal) | Chinese + English | 4 female | 6 (instruction-based) |
| 5 | Voxtral 4B | MLX-Audio (Metal) | Multilingual (no CN) | 15 (EN/FR/DE/ES/IT/PT) | 1 |

## Tone / Style Presets

Each model supports tone presets that control the voice's emotion and pacing:

**Qwen3-TTS (Models 3 & 4)** use the `instruct` parameter for rich style control:

| Tone | Description | Chinese Instruction | English Instruction |
|------|-------------|---------------------|---------------------|
| Neutral | Calm, even-paced | 平稳自然的语气，语速适中 | Calm, steady, natural tone |
| Warm | Friendly and gentle | 温暖亲切，语速偏慢 | Warm, friendly, gentle |
| Professional | Clear, authoritative | 清晰专业的播音腔 | Clear, professional broadcast |
| Storytelling | Engaging narrative | 讲故事的方式，节奏舒缓 | Engaging yet steady cadence |
| Cheerful | Bright, upbeat | 开朗愉快，节奏轻快但稳定 | Cheerful, bright, upbeat |
| Serious | Solemn, measured | 严肃庄重，语速偏慢 | Serious, solemn, measured |

**MeloTTS & Kokoro (Models 1 & 2)** use speed adjustments: Neutral (1.0x), Slow & Calm (0.85x), Brisk (1.15x).

## Cross-Chunk Consistency

Long text is split into ~200-character chunks at sentence boundaries. To keep the output uniform:

- **Same tone instruction** is applied to every chunk (Qwen3-TTS)
- **Stable generation parameters** (temperature=0.7, top_p=0.9, repetition_penalty=1.05) reduce random pace drift
- **0.3s silence padding** between chunks creates natural breathing pauses
- **Consistent speed** is applied uniformly across all chunks

## Run

```zsh
cd /path/to/taigi-tts-oneclick
chmod +x taigi_tts_oneclick.zsh
./taigi_tts_oneclick.zsh
```

The interactive flow: **Model** -> **Text** -> **Voice** -> **Tone** -> Generate.

## Notes

- first run downloads models from Hugging Face and installs dependencies
- output files are written to `output/`
- requires Python 3.11 (MeloTTS dependency constraint)
- requires `ffmpeg` or macOS `afconvert` for AAC encoding
- MeloTTS uses PyTorch MPS on Apple Silicon (falls back to CPU if unavailable)
- Kokoro, Qwen3-TTS, and Voxtral run natively on Apple Silicon via MLX
- Kokoro auto-detects Chinese vs English text and filters voice options accordingly
- long text files are automatically split into ~200-character chunks at sentence boundaries to avoid model token limits
- cached models are loaded from local paths to avoid re-downloads

## Licenses

- MeloTTS: MIT
- Kokoro: Apache 2.0
- Qwen3-TTS: Apache 2.0
- Voxtral: Apache 2.0
