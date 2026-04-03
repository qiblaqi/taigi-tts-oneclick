"""
Test suite for taigi-tts-oneclick multi-model TTS pipeline.

Test categories:
  - T1xx: Unit tests (pure functions)
  - T2xx: Model registry & dispatch structure
  - T3xx: Dependency & environment checks
  - T4xx: File & project structure validation
  - T5xx: Shell script validation
"""

from __future__ import annotations

import importlib
import os
import re
import stat
import subprocess
import sys
import unittest
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import tts_to_aac as tts


# ═══════════════════════════════════════════════════════════════════════════
# T1xx — Unit Tests: normalize_text
# ═══════════════════════════════════════════════════════════════════════════


class T100_NormalizeText(unittest.TestCase):
    """Tests for the normalize_text() function."""

    def test_t101_fullwidth_comma(self):
        self.assertIn(",", tts.normalize_text("你好，世界"))

    def test_t102_fullwidth_period(self):
        self.assertIn(".", tts.normalize_text("結束。"))

    def test_t103_fullwidth_exclamation(self):
        self.assertIn("!", tts.normalize_text("太好了！"))

    def test_t104_fullwidth_question(self):
        self.assertIn("?", tts.normalize_text("你好嗎？"))

    def test_t105_corner_brackets(self):
        result = tts.normalize_text("「你好」")
        self.assertNotIn("\u300c", result)
        self.assertNotIn("\u300d", result)

    def test_t106_double_corner_brackets(self):
        result = tts.normalize_text("『引用』")
        self.assertNotIn("\u300e", result)
        self.assertNotIn("\u300f", result)

    def test_t107_enumeration_comma(self):
        self.assertIn(",", tts.normalize_text("一、二、三"))

    def test_t108_collapse_whitespace(self):
        result = tts.normalize_text("你好   世界")
        self.assertNotIn("  ", result)

    def test_t109_strip_leading_trailing(self):
        result = tts.normalize_text("  你好  ")
        self.assertEqual(result, result.strip())

    def test_t110_nfkc_normalization(self):
        # Fullwidth latin A -> normal A
        result = tts.normalize_text("\uff21\uff22\uff23")
        self.assertEqual(result, "ABC")

    def test_t111_empty_string(self):
        result = tts.normalize_text("")
        self.assertEqual(result, "")

    def test_t112_pure_ascii(self):
        result = tts.normalize_text("Hello, world!")
        self.assertEqual(result, "Hello, world!")

    def test_t113_mixed_chinese_english(self):
        result = tts.normalize_text("Hello，世界！")
        self.assertIn(",", result)
        self.assertIn("!", result)

    def test_t114_tilde_replacement(self):
        result = tts.normalize_text("好～棒")
        self.assertNotIn("\uff5e", result)

    def test_t115_fullwidth_colon_semicolon(self):
        result = tts.normalize_text("注意：重要；備註")
        self.assertIn(":", result)
        self.assertIn(";", result)

    def test_t116_fullwidth_parentheses(self):
        result = tts.normalize_text("（括號）")
        self.assertIn("(", result)
        self.assertIn(")", result)


# ═══════════════════════════════════════════════════════════════════════════
# T1xx — Unit Tests: contains_han_characters
# ═══════════════════════════════════════════════════════════════════════════


class T120_ContainsHanCharacters(unittest.TestCase):
    """Tests for the contains_han_characters() function."""

    def test_t121_pure_chinese(self):
        self.assertTrue(tts.contains_han_characters("你好世界"))

    def test_t122_pure_english(self):
        self.assertFalse(tts.contains_han_characters("Hello world"))

    def test_t123_mixed(self):
        self.assertTrue(tts.contains_han_characters("Hello 世界"))

    def test_t124_empty(self):
        self.assertFalse(tts.contains_han_characters(""))

    def test_t125_numbers_only(self):
        self.assertFalse(tts.contains_han_characters("12345"))

    def test_t126_punctuation_only(self):
        self.assertFalse(tts.contains_han_characters(",.!?"))

    def test_t127_single_han(self):
        self.assertTrue(tts.contains_han_characters("a好b"))

    def test_t128_japanese_kanji_in_cjk_range(self):
        # Kanji shared with Chinese should be detected
        self.assertTrue(tts.contains_han_characters("漢字"))

    def test_t129_emoji_no_han(self):
        self.assertFalse(tts.contains_han_characters("Hello 🎉"))


# ═══════════════════════════════════════════════════════════════════════════
# T2xx — Model Registry & Dispatch
# ═══════════════════════════════════════════════════════════════════════════


class T200_ModelRegistry(unittest.TestCase):
    """Tests for the MODELS registry and BACKENDS dispatch table."""

    def test_t201_three_models_registered(self):
        self.assertEqual(len(tts.MODELS), 3)

    def test_t202_keys_are_1_2_3(self):
        self.assertEqual(set(tts.MODELS.keys()), {"1", "2", "3"})

    def test_t203_each_model_has_required_fields(self):
        for key, info in tts.MODELS.items():
            with self.subTest(model=key):
                self.assertIn("name", info)
                self.assertIn("desc", info)
                self.assertIn("backend", info)

    def test_t204_backend_keys_match_dispatch(self):
        for key, info in tts.MODELS.items():
            with self.subTest(model=key):
                self.assertIn(info["backend"], tts.BACKENDS)

    def test_t205_backends_are_callable(self):
        for name, fn in tts.BACKENDS.items():
            with self.subTest(backend=name):
                self.assertTrue(callable(fn))

    def test_t206_model_1_is_melotts(self):
        self.assertEqual(tts.MODELS["1"]["backend"], "melotts")

    def test_t207_model_2_is_kokoro(self):
        self.assertEqual(tts.MODELS["2"]["backend"], "kokoro")

    def test_t208_model_3_is_qwen3tts(self):
        self.assertEqual(tts.MODELS["3"]["backend"], "qwen3tts")

    def test_t209_no_duplicate_backend_names(self):
        backends = [info["backend"] for info in tts.MODELS.values()]
        self.assertEqual(len(backends), len(set(backends)))

    def test_t210_no_duplicate_model_names(self):
        names = [info["name"] for info in tts.MODELS.values()]
        self.assertEqual(len(names), len(set(names)))


# ═══════════════════════════════════════════════════════════════════════════
# T2xx — Text Examples
# ═══════════════════════════════════════════════════════════════════════════


class T220_TextExamples(unittest.TestCase):
    """Tests for the TEXT_EXAMPLES list."""

    def test_t221_examples_not_empty(self):
        self.assertGreater(len(tts.TEXT_EXAMPLES), 0)

    def test_t222_all_examples_are_strings(self):
        for i, ex in enumerate(tts.TEXT_EXAMPLES):
            with self.subTest(index=i):
                self.assertIsInstance(ex, str)

    def test_t223_no_empty_examples(self):
        for i, ex in enumerate(tts.TEXT_EXAMPLES):
            with self.subTest(index=i):
                self.assertTrue(len(ex.strip()) > 0)

    def test_t224_has_chinese_example(self):
        has_chinese = any(tts.contains_han_characters(ex) for ex in tts.TEXT_EXAMPLES)
        self.assertTrue(has_chinese, "Should have at least one Chinese example")

    def test_t225_has_english_example(self):
        has_english = any(not tts.contains_han_characters(ex) for ex in tts.TEXT_EXAMPLES)
        self.assertTrue(has_english, "Should have at least one English example")


# ═══════════════════════════════════════════════════════════════════════════
# T2xx — Constants & Config
# ═══════════════════════════════════════════════════════════════════════════


class T230_Constants(unittest.TestCase):
    """Tests for module-level constants."""

    def test_t231_output_dir_is_path(self):
        self.assertIsInstance(tts.OUTPUT_DIR, Path)

    def test_t232_output_dir_points_to_output(self):
        self.assertEqual(tts.OUTPUT_DIR.name, "output")

    def test_t233_default_speed_is_float(self):
        self.assertIsInstance(tts.DEFAULT_SPEED, float)

    def test_t234_default_speed_positive(self):
        self.assertGreater(tts.DEFAULT_SPEED, 0)


# ═══════════════════════════════════════════════════════════════════════════
# T3xx — Dependency & Environment Checks
# ═══════════════════════════════════════════════════════════════════════════


class T300_Dependencies(unittest.TestCase):
    """Check whether required packages are importable."""

    def test_t301_torch_importable(self):
        try:
            import torch
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "PyTorch (torch) must be importable")

    def test_t302_melotts_importable(self):
        try:
            from melo.api import TTS
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "MeloTTS (melo.api.TTS) must be importable")

    def test_t303_mlx_audio_importable(self):
        try:
            import mlx_audio
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "mlx-audio must be importable")

    def test_t304_mlx_audio_load_model(self):
        try:
            from mlx_audio.tts.utils import load_model
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "mlx_audio.tts.utils.load_model must be importable")

    def test_t305_soundfile_importable(self):
        try:
            import soundfile
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "soundfile must be importable")

    def test_t306_mlx_core_importable(self):
        try:
            import mlx.core
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "mlx.core must be importable")

    def test_t307_misaki_zh_importable(self):
        try:
            import misaki
            available = True
        except ImportError:
            available = False
        self.assertTrue(available, "misaki (for Kokoro Chinese) must be importable")


class T310_SystemTools(unittest.TestCase):
    """Check system-level tools availability."""

    def test_t311_ffmpeg_or_afconvert_available(self):
        import shutil
        has_ffmpeg = shutil.which("ffmpeg") is not None
        has_afconvert = shutil.which("afconvert") is not None
        self.assertTrue(
            has_ffmpeg or has_afconvert,
            "Either ffmpeg or afconvert must be available for AAC encoding",
        )

    def test_t312_python_version_3_11(self):
        self.assertEqual(
            (sys.version_info.major, sys.version_info.minor),
            (3, 11),
            f"Expected Python 3.11, got {sys.version_info.major}.{sys.version_info.minor}",
        )


class T320_MPS(unittest.TestCase):
    """Check Apple Silicon MPS backend status."""

    def test_t321_torch_mps_backend_exists(self):
        import torch
        self.assertTrue(
            hasattr(torch.backends, "mps"),
            "torch.backends.mps should exist on macOS",
        )

    def test_t322_mps_available_on_apple_silicon(self):
        import torch
        if sys.platform == "darwin":
            # On Apple Silicon, MPS should be available
            # This may be False on Intel Macs — mark as info
            available = torch.backends.mps.is_available()
            self.assertTrue(
                available,
                "MPS should be available on Apple Silicon Mac",
            )
        else:
            self.skipTest("Not on macOS")

    def test_t323_mps_not_force_disabled(self):
        """Verify the old CPU-forcing hack is removed."""
        source = Path(PROJECT_ROOT / "tts_to_aac.py").read_text()
        self.assertNotIn(
            "is_available = lambda: False",
            source,
            "MPS should NOT be force-disabled; the old hack must be removed",
        )


# ═══════════════════════════════════════════════════════════════════════════
# T4xx — File & Project Structure
# ═══════════════════════════════════════════════════════════════════════════


class T400_ProjectStructure(unittest.TestCase):
    """Validate project files and structure."""

    def test_t401_main_script_exists(self):
        self.assertTrue((PROJECT_ROOT / "tts_to_aac.py").is_file())

    def test_t402_shell_script_exists(self):
        self.assertTrue((PROJECT_ROOT / "taigi_tts_oneclick.zsh").is_file())

    def test_t403_requirements_exists(self):
        self.assertTrue((PROJECT_ROOT / "requirements.txt").is_file())

    def test_t404_readme_exists(self):
        self.assertTrue((PROJECT_ROOT / "README.md").is_file())

    def test_t405_gitignore_exists(self):
        self.assertTrue((PROJECT_ROOT / ".gitignore").is_file())

    def test_t406_shell_script_executable(self):
        zsh = PROJECT_ROOT / "taigi_tts_oneclick.zsh"
        mode = zsh.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "Shell script should be executable")

    def test_t407_gitignore_covers_venv(self):
        content = (PROJECT_ROOT / ".gitignore").read_text()
        self.assertIn(".venv", content)

    def test_t408_gitignore_covers_output(self):
        content = (PROJECT_ROOT / ".gitignore").read_text()
        self.assertIn("output", content)

    def test_t409_gitignore_covers_pycache(self):
        content = (PROJECT_ROOT / ".gitignore").read_text()
        self.assertIn("__pycache__", content)


class T410_RequirementsContent(unittest.TestCase):
    """Validate requirements.txt content."""

    def setUp(self):
        self.content = (PROJECT_ROOT / "requirements.txt").read_text()

    def test_t411_has_melotts(self):
        self.assertIn("MeloTTS", self.content)

    def test_t412_has_mlx_audio(self):
        self.assertIn("mlx-audio", self.content)

    def test_t413_has_misaki_zh(self):
        self.assertIn("misaki[zh]", self.content)

    def test_t414_has_soundfile(self):
        self.assertIn("soundfile", self.content)


class T420_ReadmeContent(unittest.TestCase):
    """Validate README.md documents all 3 models."""

    def setUp(self):
        self.content = (PROJECT_ROOT / "README.md").read_text()

    def test_t421_mentions_melotts(self):
        self.assertIn("MeloTTS", self.content)

    def test_t422_mentions_kokoro(self):
        self.assertIn("Kokoro", self.content)

    def test_t423_mentions_qwen3(self):
        self.assertIn("Qwen3-TTS", self.content)

    def test_t424_mentions_mps(self):
        self.assertIn("MPS", self.content)

    def test_t425_mentions_mlx(self):
        self.assertIn("MLX", self.content)


# ═══════════════════════════════════════════════════════════════════════════
# T5xx — Shell Script Validation
# ═══════════════════════════════════════════════════════════════════════════


class T500_ShellScript(unittest.TestCase):
    """Validate the zsh launcher script content."""

    def setUp(self):
        self.content = (PROJECT_ROOT / "taigi_tts_oneclick.zsh").read_text()

    def test_t501_has_shebang(self):
        self.assertTrue(self.content.startswith("#!/bin/zsh"))

    def test_t502_has_set_euo_pipefail(self):
        self.assertIn("set -euo pipefail", self.content)

    def test_t503_checks_python311(self):
        self.assertIn("python3.11", self.content)

    def test_t504_checks_ffmpeg_or_afconvert(self):
        self.assertIn("ffmpeg", self.content)
        self.assertIn("afconvert", self.content)

    def test_t505_exports_mps_fallback(self):
        self.assertIn("PYTORCH_ENABLE_MPS_FALLBACK", self.content)

    def test_t506_checks_mlx_audio_import(self):
        self.assertIn("import mlx_audio", self.content)

    def test_t507_checks_soundfile_import(self):
        self.assertIn("import soundfile", self.content)

    def test_t508_syntax_valid(self):
        """Run zsh -n to check syntax without executing."""
        result = subprocess.run(
            ["zsh", "-n", str(PROJECT_ROOT / "taigi_tts_oneclick.zsh")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"zsh syntax error: {result.stderr}")


# ═══════════════════════════════════════════════════════════════════════════
# T1xx — AAC Encoding Functions
# ═══════════════════════════════════════════════════════════════════════════


class T130_AACEncoding(unittest.TestCase):
    """Tests for AAC encoding helper selection."""

    def test_t131_encode_aac_function_exists(self):
        self.assertTrue(callable(tts.encode_aac))

    def test_t132_encode_with_ffmpeg_function_exists(self):
        self.assertTrue(callable(tts.encode_with_ffmpeg))

    def test_t133_encode_with_afconvert_function_exists(self):
        self.assertTrue(callable(tts.encode_with_afconvert))


# ═══════════════════════════════════════════════════════════════════════════
# T2xx — Backend Function Signatures
# ═══════════════════════════════════════════════════════════════════════════


class T240_BackendSignatures(unittest.TestCase):
    """Verify backend functions accept (text, speed, voice) parameters."""

    def test_t241_melotts_signature(self):
        import inspect
        sig = inspect.signature(tts.run_melotts)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["text", "speed", "voice"])

    def test_t242_kokoro_signature(self):
        import inspect
        sig = inspect.signature(tts.run_kokoro)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["text", "speed", "voice"])

    def test_t243_qwen3tts_signature(self):
        import inspect
        sig = inspect.signature(tts.run_qwen3tts)
        params = list(sig.parameters.keys())
        self.assertEqual(params, ["text", "speed", "voice"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
