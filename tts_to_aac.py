# from __future__ import annotations

# import re
# import shutil
# import subprocess
# import sys
# import unicodedata
# from datetime import datetime
# from pathlib import Path

# import torch

# if sys.platform == "darwin" and hasattr(torch.backends, "mps"):
#     torch.backends.mps.is_available = lambda: False

# from melo.api import TTS


# OUTPUT_DIR = Path(__file__).resolve().parent / "output"
# LANGUAGE = "ZH"
# DEFAULT_SPEED = 1.0


# def read_text() -> str:
#     print("Enter Mandarin Chinese text to synthesize.")
#     print("Press Enter on an empty line to finish.\n")
#     print("You can input Traditional Chinese or Simplified Chinese.")
#     print("This script now generates Taiwan Mandarin style Chinese speech.\n")

#     lines: list[str] = []
#     while True:
#         try:
#             line = input("> " if not lines else "")
#         except EOFError:
#             break
#         if line == "":
#             break
#         lines.append(line)

#     text = "\n".join(lines).strip()
#     if not text:
#         raise SystemExit("No text entered. Abort.")
#     return text


# def normalize_text(text: str) -> str:
#     normalized = unicodedata.normalize("NFKC", text)
#     replacements = {
#         "，": ",",
#         "。": ".",
#         "！": "!",
#         "？": "?",
#         "：": ":",
#         "；": ";",
#         "（": "(",
#         "）": ")",
#         "「": '"',
#         "」": '"',
#         "『": '"',
#         "』": '"',
#         "、": ",",
#         "～": " ",
#     }
#     for source, target in replacements.items():
#         normalized = normalized.replace(source, target)
#     normalized = re.sub(r"\s+", " ", normalized).strip()
#     return normalized


# def contains_han_characters(text: str) -> bool:
#     return any("\u4e00" <= char <= "\u9fff" for char in text)


# def encode_with_ffmpeg(wav_path: Path, out_path: Path) -> None:
#     cmd = [
#         "ffmpeg",
#         "-y",
#         "-i",
#         str(wav_path),
#         "-c:a",
#         "aac",
#         "-b:a",
#         "96k",
#         str(out_path),
#     ]
#     subprocess.run(cmd, check=True)


# def encode_with_afconvert(wav_path: Path, out_path: Path) -> None:
#     cmd = [
#         "afconvert",
#         "-f",
#         "m4af",
#         "-d",
#         "aac",
#         "-b",
#         "96000",
#         str(wav_path),
#         str(out_path),
#     ]
#     subprocess.run(cmd, check=True)


# def encode_aac(wav_path: Path, out_path: Path) -> None:
#     if shutil.which("ffmpeg"):
#         encode_with_ffmpeg(wav_path, out_path)
#         return
#     if shutil.which("afconvert"):
#         encode_with_afconvert(wav_path, out_path)
#         return
#     raise RuntimeError("Neither ffmpeg nor afconvert is available.")


# def main() -> int:
#     text = normalize_text(read_text())
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     if not contains_han_characters(text):
#         raise SystemExit("Input must contain Chinese characters.")

#     print("Generating speech...")
#     model = TTS(language=LANGUAGE, device="cpu")
#     speaker_ids = model.hps.data.spk2id
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     wav_path = OUTPUT_DIR / f"mandarin_tts_{timestamp}.wav"
#     aac_path = OUTPUT_DIR / f"mandarin_tts_{timestamp}.m4a"
#     model.tts_to_file(text, speaker_ids["ZH"], str(wav_path), speed=DEFAULT_SPEED)

#     print("Encoding AAC...")
#     encode_aac(wav_path, aac_path)
#     wav_path.unlink(missing_ok=True)

#     print(f"Done: {aac_path}")
#     return 0


# if __name__ == "__main__":
#     sys.exit(main())
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import torch

if sys.platform == "darwin" and hasattr(torch.backends, "mps"):
    torch.backends.mps.is_available = lambda: False

from melo.api import TTS


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
LANGUAGE = "ZH"
DEFAULT_SPEED = 1.0


# Predefined text examples for option 1
TEXT_SOURCES = [
    "你好呀，我是趙祺的個人助理，小愛。",
    "歡迎使用梅洛語音合成系統，這是一個開源項目。",
    "今天天氣很好，適合出去散步。",
    "人工智能技術正在快速發展，改變著我們的生活。",
    "北京是中国的首都，也是一个历史文化名城。",
]


def display_menu() -> None:
    """Display the selection menu."""
    print("\n" + "=" * 50)
    print("请选择文本来源：")
    print("=" * 50)
    print("1. 从示例文本中选择 (Select from examples)")
    print("2. 手动输入文本 (Enter text manually)")
    print("3. 从目录选择文件 (Select file from directory)")
    print("-" * 50)


def select_from_examples() -> str:
    """Allow user to select from predefined text examples."""
    print("\n示例文本 (Examples):")
    print("-" * 40)
    for i, text in enumerate(TEXT_SOURCES, 1):
        # Truncate long texts for display
        display_text = text if len(text) <= 40 else text[:37] + "..."
        print(f"  {i}. {display_text}")
    
    while True:
        try:
            choice = input(f"\n请选择 (1-{len(TEXT_SOURCES)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(TEXT_SOURCES):
                selected = TEXT_SOURCES[idx]
                print(f"\n选中文本：{selected}\n")
                return selected
            else:
                print(f"请输入 1-{len(TEXT_SOURCES)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")


def enter_text_manually() -> str:
    """Allow user to manually enter text."""
    print("请输入中文文本（Mandarin Chinese）。")
    print("输入空行结束。可以输入繁体或简体中文。")
    print("本脚本现在生成台湾普通话风格的中文语音。\n")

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
        raise SystemExit("未输入文本。中止。")
    return text


def select_file_from_directory() -> str:
    """Allow user to select a text file from the current directory."""
    current_dir = Path.cwd()
    
    # Get list of text files
    text_extensions = {".txt", ".md", ".json", ".yml", ".yaml"}
    files = []
    for ext in text_extensions:
        files.extend(current_dir.glob(f"*{ext}"))
    
    # Also include .py, .js, etc. for flexibility
    files.extend(current_dir.glob("*.tsv"))
    
    # Remove duplicates and sort
    files = sorted(set(files), key=lambda p: p.name.lower())
    
    if not files:
        print("错误：当前目录中没有找到文本文件。")
        raise SystemExit(1)
    
    print(f"\n当前目录中的文本文件 ({len(files)} 个文件):")
    print("-" * 40)
    for i, file_path in enumerate(files, 1):
        print(f"  {i}. {file_path.name}")
    
    while True:
        try:
            choice = input(f"\n请选择文件 (1-{len(files)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                file_path = files[idx]
                try:
                    text = file_path.read_text(encoding="utf-8")
                    print(f"\n读取文件：{file_path.name}")
                    print(f"内容预览: {text[:50]}..." if len(text) > 50 else f"内容：{text}")
                    return text.strip()
                except UnicodeDecodeError:
                    # Try with different encoding
                    try:
                        text = file_path.read_text(encoding="gbk")
                        print(f"\n读取文件：{file_path.name} (GBK encoding)")
                        return text.strip()
                    except Exception as e:
                        print(f"错误：无法读取文件 - {e}")
            else:
                print(f"请输入 1-{len(files)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")


def read_text() -> str:
    """Main function to handle text input with numbered menu."""
    display_menu()
    
    while True:
        try:
            choice = input("选择选项 (1/2/3): ").strip()
            
            if choice == "1":
                return select_from_examples()
            elif choice == "2":
                return enter_text_manually()
            elif choice == "3":
                return select_file_from_directory()
            else:
                print("请输入 1、2 或 3")
        except KeyboardInterrupt:
            print("\n\n操作已取消。")
            raise SystemExit(0)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    replacements = {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "、": ",",
        "～": " ",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def contains_han_characters(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def encode_with_ffmpeg(wav_path: Path, out_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def encode_with_afconvert(wav_path: Path, out_path: Path) -> None:
    cmd = [
        "afconvert",
        "-f",
        "m4af",
        "-d",
        "aac",
        "-b",
        "96000",
        str(wav_path),
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def encode_aac(wav_path: Path, out_path: Path) -> None:
    if shutil.which("ffmpeg"):
        encode_with_ffmpeg(wav_path, out_path)
        return
    if shutil.which("afconvert"):
        encode_with_afconvert(wav_path, out_path)
        return
    raise RuntimeError("Neither ffmpeg nor afconvert is available.")


def main() -> int:
    text = normalize_text(read_text())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not contains_han_characters(text):
        raise SystemExit("输入必须包含中文字符。")

    print("\n生成语音...")
    model = TTS(language=LANGUAGE, device="cpu")
    speaker_ids = model.hps.data.spk2id
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = OUTPUT_DIR / f"mandarin_tts_{timestamp}.wav"
    aac_path = OUTPUT_DIR / f"mandarin_tts_{timestamp}.m4a"
    model.tts_to_file(text, speaker_ids["ZH"], str(wav_path), speed=DEFAULT_SPEED)

    print("编码 AAC...")
    encode_aac(wav_path, aac_path)
    wav_path.unlink(missing_ok=True)

    print(f"完成：{aac_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
