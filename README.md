# Mandarin Chinese TTS One-Click Script

This folder contains a one-click `zsh` script that:

- prompts you for Mandarin Chinese text in Terminal
- accepts Traditional Chinese or Simplified Chinese
- uses the Hugging Face open-source model `myshell-ai/MeloTTS-Chinese`
- generates speech
- encodes the output as AAC `.m4a`

Important:

- example input: `你好呀，我是趙祺的個人助理，小愛。`
- the script now targets Mandarin Chinese speech, not Taiwanese Hokkien
- the setup should use Python 3.11 because the official MeloTTS dependency stack is not stable on Python 3.12
- first run downloads the model from Hugging Face

## Run

```zsh
cd /Users/qizhao/Developer/taigi-tts-oneclick
chmod +x taigi_tts_oneclick.zsh
./taigi_tts_oneclick.zsh
```

## Notes

- first run downloads the model from Hugging Face
- output files are written to `output/`
- the model license on Hugging Face is `CC-BY-NC-4.0`
