# Multi-Model TTS One-Click Script

This folder contains a one-click `zsh` script that:

- lets you choose from 3 TTS models
- prompts you for text in Terminal (examples, manual input, or file)
- generates speech and encodes the output as AAC `.m4a`

## Models

| # | Model | Backend | Apple Silicon | Languages |
|---|-------|---------|---------------|-----------|
| 1 | MeloTTS-Chinese | PyTorch (MPS) | MPS acceleration | Mandarin Chinese |
| 2 | Kokoro 82M | MLX-Audio (Metal) | Native MLX | Chinese + English |
| 3 | Qwen3-TTS 0.6B | MLX-Audio (Metal) | Native MLX | Chinese + English |

## Run

```zsh
cd /Users/qizhao/Developer/taigi-tts-oneclick
chmod +x taigi_tts_oneclick.zsh
./taigi_tts_oneclick.zsh
```

## Notes

- first run downloads models from Hugging Face and installs dependencies
- output files are written to `output/`
- requires Python 3.11 (MeloTTS dependency constraint)
- requires `ffmpeg` or macOS `afconvert` for AAC encoding
- MeloTTS uses PyTorch MPS on Apple Silicon (falls back to CPU if unavailable)
- Kokoro and Qwen3-TTS run natively on Apple Silicon via MLX
- Kokoro and Qwen3-TTS auto-detect Chinese vs English text and select the appropriate voice

## Licenses

- MeloTTS: MIT
- Kokoro: Apache 2.0
- Qwen3-TTS: Apache 2.0
