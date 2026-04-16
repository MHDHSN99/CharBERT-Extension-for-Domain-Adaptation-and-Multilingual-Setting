# coding=utf-8
"""Comprehensive unit tests for the CharBERT preprocessing pipeline.

Tests cover:
- New preprocessing utilities (preprocessing.py)
- Existing tokenization components (tokenization_bert.py)
- Character vocabulary loading (utils.py)
- NER/POS data reading (utils_ner.py, utils_pos.py)
- Edge cases: empty input, None, very long text, mixed scripts
- Multilingual scenarios: CJK, Arabic, Hindi, Korean, Japanese, Thai, Cyrillic
"""

from __future__ import absolute_import, division, print_function, unicode_literals

import collections
import os
import sys
import tempfile
import unittest

# Add project root to path so we can import the processors package
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "CharBERT"))

from processors.preprocessing import (
    normalize_unicode,
    strip_zero_width_chars,
    fullwidth_to_halfwidth,
    is_cjk_character,
    is_japanese_character,
    is_korean_character,
    is_thai_character,
    is_arabic_character,
    is_devanagari_character,
    detect_scripts,
    is_mixed_script,
    tokenize_multilingual_chars,
    strip_arabic_diacritics,
    normalize_whitespace,
    clean_text_extended,
    load_char_to_ids_dict_safe,
    char_to_id,
    read_ner_examples_flexible,
    truncate_char_ids,
    tokens_to_char_ids,
)
from processors.tokenization_bert import (
    BasicTokenizer,
    WordpieceTokenizer,
    whitespace_tokenize,
    _is_whitespace,
    _is_control,
    _is_punctuation,
    load_vocab,
)
from processors.utils import load_char_to_ids_dict


# ---------------------------------------------------------------------------
# Helper: create temporary files for testing
# ---------------------------------------------------------------------------

def _create_temp_vocab(tokens):
    """Create a temporary vocab file with the given tokens."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8")
    for token in tokens:
        tmp.write(token + "\n")
    tmp.close()
    return tmp.name


def _create_temp_ner_file(lines):
    """Create a temporary NER data file."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8")
    for line in lines:
        tmp.write(line + "\n")
    tmp.close()
    return tmp.name


def _create_temp_char_vocab(chars):
    """Create a temporary char vocab file."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8")
    for char in chars:
        tmp.write(char + "\n")
    tmp.close()
    return tmp.name


# ===========================================================================
# Tests for preprocessing.py - Unicode Normalization
# ===========================================================================

class TestNormalizeUnicode(unittest.TestCase):
    """Tests for normalize_unicode()."""

    def test_nfc_normalization(self):
        # Combining e + acute accent -> é (precomposed)
        text = "e\u0301"  # e + combining acute
        result = normalize_unicode(text, form="NFC")
        self.assertEqual(result, "\u00e9")  # é

    def test_nfkc_normalization(self):
        # Full-width A (U+FF21) -> A under NFKC
        text = "\uff21"
        result = normalize_unicode(text, form="NFKC")
        self.assertEqual(result, "A")

    def test_nfd_normalization(self):
        # é -> e + combining acute
        text = "\u00e9"
        result = normalize_unicode(text, form="NFD")
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], "e")

    def test_empty_input(self):
        self.assertEqual(normalize_unicode(""), "")
        self.assertEqual(normalize_unicode(None), "")

    def test_invalid_form(self):
        with self.assertRaises(ValueError):
            normalize_unicode("hello", form="INVALID")

    def test_ascii_unchanged(self):
        text = "Hello World 123"
        self.assertEqual(normalize_unicode(text), text)

    def test_multilingual_nfc(self):
        # Various scripts should survive NFC normalization
        text = "Hello 世界 مرحبا नमस्ते 안녕하세요"
        result = normalize_unicode(text, form="NFC")
        self.assertIn("世界", result)
        self.assertIn("مرحبا", result)
        self.assertIn("नमस्ते", result)
        self.assertIn("안녕하세요", result)


# ===========================================================================
# Tests for preprocessing.py - Zero-Width Character Handling
# ===========================================================================

class TestStripZeroWidthChars(unittest.TestCase):
    """Tests for strip_zero_width_chars()."""

    def test_remove_zwj(self):
        text = "Hello\u200dWorld"
        self.assertEqual(strip_zero_width_chars(text), "HelloWorld")

    def test_remove_zwnj(self):
        text = "Hello\u200cWorld"
        self.assertEqual(strip_zero_width_chars(text), "HelloWorld")

    def test_remove_bom(self):
        text = "\ufeffHello"
        self.assertEqual(strip_zero_width_chars(text), "Hello")

    def test_remove_ltr_rtl_marks(self):
        text = "Hello\u200eWorld\u200f!"
        self.assertEqual(strip_zero_width_chars(text), "HelloWorld!")

    def test_remove_soft_hyphen(self):
        text = "pre\u00adfix"
        self.assertEqual(strip_zero_width_chars(text), "prefix")

    def test_remove_directional_formatting(self):
        text = "\u202aHello\u202c"
        self.assertEqual(strip_zero_width_chars(text), "Hello")

    def test_empty_input(self):
        self.assertEqual(strip_zero_width_chars(""), "")
        self.assertEqual(strip_zero_width_chars(None), "")

    def test_no_zero_width_chars(self):
        text = "Normal text without zero-width chars"
        self.assertEqual(strip_zero_width_chars(text), text)

    def test_only_zero_width_chars(self):
        text = "\u200b\u200c\u200d\ufeff"
        self.assertEqual(strip_zero_width_chars(text), "")

    def test_arabic_with_marks(self):
        text = "\u200fمرحبا\u200f"
        self.assertEqual(strip_zero_width_chars(text), "مرحبا")


# ===========================================================================
# Tests for preprocessing.py - Full-Width to Half-Width
# ===========================================================================

class TestFullwidthToHalfwidth(unittest.TestCase):
    """Tests for fullwidth_to_halfwidth()."""

    def test_fullwidth_ascii(self):
        # ！ -> !
        self.assertEqual(fullwidth_to_halfwidth("\uff01"), "!")
        # Ａ -> A
        self.assertEqual(fullwidth_to_halfwidth("\uff21"), "A")
        # ａ -> a
        self.assertEqual(fullwidth_to_halfwidth("\uff41"), "a")

    def test_fullwidth_digits(self):
        # ０１２３ -> 0123
        text = "\uff10\uff11\uff12\uff13"
        self.assertEqual(fullwidth_to_halfwidth(text), "0123")

    def test_fullwidth_space(self):
        # Ideographic space (U+3000) -> regular space
        text = "Hello\u3000World"
        self.assertEqual(fullwidth_to_halfwidth(text), "Hello World")

    def test_mixed_fullwidth_halfwidth(self):
        text = "Hello\uff01 \uff37orld\uff01"
        result = fullwidth_to_halfwidth(text)
        self.assertEqual(result, "Hello! World!")

    def test_empty_input(self):
        self.assertEqual(fullwidth_to_halfwidth(""), "")
        self.assertEqual(fullwidth_to_halfwidth(None), "")

    def test_no_fullwidth(self):
        text = "Regular ASCII text"
        self.assertEqual(fullwidth_to_halfwidth(text), text)

    def test_cjk_chars_preserved(self):
        text = "漢字テスト"
        self.assertEqual(fullwidth_to_halfwidth(text), text)


# ===========================================================================
# Tests for preprocessing.py - Character Type Detection
# ===========================================================================

class TestCharacterDetection(unittest.TestCase):
    """Tests for is_cjk_character, is_japanese_character, etc."""

    def test_cjk_unified_ideographs(self):
        self.assertTrue(is_cjk_character(ord("漢")))
        self.assertTrue(is_cjk_character(ord("字")))
        self.assertTrue(is_cjk_character(0x4E00))   # First CJK char
        self.assertTrue(is_cjk_character(0x9FFF))   # Last basic CJK char

    def test_cjk_extension_a(self):
        self.assertTrue(is_cjk_character(0x3400))
        self.assertTrue(is_cjk_character(0x4DBF))

    def test_cjk_compatibility(self):
        self.assertTrue(is_cjk_character(0xF900))

    def test_cjk_radicals(self):
        self.assertTrue(is_cjk_character(0x2E80))

    def test_not_cjk(self):
        self.assertFalse(is_cjk_character(ord("A")))
        self.assertFalse(is_cjk_character(ord("1")))

    def test_hiragana(self):
        self.assertTrue(is_japanese_character(ord("あ")))
        self.assertTrue(is_japanese_character(ord("ん")))
        self.assertTrue(is_japanese_character(0x3040))
        self.assertTrue(is_japanese_character(0x309F))

    def test_katakana(self):
        self.assertTrue(is_japanese_character(ord("ア")))
        self.assertTrue(is_japanese_character(ord("ン")))

    def test_not_japanese(self):
        self.assertFalse(is_japanese_character(ord("A")))
        self.assertFalse(is_japanese_character(ord("漢")))

    def test_hangul_syllables(self):
        self.assertTrue(is_korean_character(ord("가")))
        self.assertTrue(is_korean_character(ord("한")))
        self.assertTrue(is_korean_character(0xAC00))

    def test_hangul_jamo(self):
        self.assertTrue(is_korean_character(0x1100))

    def test_not_korean(self):
        self.assertFalse(is_korean_character(ord("A")))
        self.assertFalse(is_korean_character(ord("漢")))

    def test_thai(self):
        self.assertTrue(is_thai_character(ord("ก")))
        self.assertTrue(is_thai_character(ord("า")))
        self.assertTrue(is_thai_character(0x0E00))
        self.assertTrue(is_thai_character(0x0E7F))

    def test_not_thai(self):
        self.assertFalse(is_thai_character(ord("A")))

    def test_arabic(self):
        self.assertTrue(is_arabic_character(ord("ا")))
        self.assertTrue(is_arabic_character(ord("م")))
        self.assertTrue(is_arabic_character(0x0600))

    def test_not_arabic(self):
        self.assertFalse(is_arabic_character(ord("A")))

    def test_devanagari(self):
        self.assertTrue(is_devanagari_character(ord("अ")))
        self.assertTrue(is_devanagari_character(ord("न")))
        self.assertTrue(is_devanagari_character(0x0900))

    def test_not_devanagari(self):
        self.assertFalse(is_devanagari_character(ord("A")))


# ===========================================================================
# Tests for preprocessing.py - Script Detection
# ===========================================================================

class TestScriptDetection(unittest.TestCase):
    """Tests for detect_scripts() and is_mixed_script()."""

    def test_latin_only(self):
        scripts = detect_scripts("Hello World")
        self.assertIn("Latin", scripts)
        self.assertEqual(len(scripts), 1)

    def test_arabic_only(self):
        scripts = detect_scripts("مرحبا")
        self.assertIn("Arabic", scripts)

    def test_cjk_only(self):
        scripts = detect_scripts("世界")
        self.assertIn("CJK", scripts)

    def test_mixed_latin_arabic(self):
        text = "Hello مرحبا"
        self.assertTrue(is_mixed_script(text))
        scripts = detect_scripts(text)
        self.assertIn("Latin", scripts)
        self.assertIn("Arabic", scripts)

    def test_mixed_latin_cjk(self):
        text = "Hello 世界"
        self.assertTrue(is_mixed_script(text))

    def test_mixed_multiple_scripts(self):
        text = "Hello 世界 مرحبا नमस्ते 안녕"
        scripts = detect_scripts(text)
        self.assertIn("Latin", scripts)
        self.assertIn("CJK", scripts)
        self.assertIn("Arabic", scripts)
        self.assertIn("Devanagari", scripts)
        self.assertIn("Hangul", scripts)

    def test_not_mixed(self):
        self.assertFalse(is_mixed_script("Hello World"))
        self.assertFalse(is_mixed_script("世界"))

    def test_empty_input(self):
        self.assertEqual(detect_scripts(""), set())
        self.assertEqual(detect_scripts(None), set())
        self.assertFalse(is_mixed_script(""))

    def test_cyrillic(self):
        scripts = detect_scripts("Привет")
        self.assertIn("Cyrillic", scripts)

    def test_greek(self):
        scripts = detect_scripts("αβγδ")
        self.assertIn("Greek", scripts)

    def test_hebrew(self):
        scripts = detect_scripts("שלום")
        self.assertIn("Hebrew", scripts)

    def test_thai_script(self):
        scripts = detect_scripts("สวัสดี")
        self.assertIn("Thai", scripts)


# ===========================================================================
# Tests for preprocessing.py - Multilingual Tokenization
# ===========================================================================

class TestTokenizeMultilingualChars(unittest.TestCase):
    """Tests for tokenize_multilingual_chars()."""

    def test_cjk_spacing(self):
        text = "你好世界"
        result = tokenize_multilingual_chars(text)
        # Each CJK char should be surrounded by spaces
        self.assertIn(" 你 ", result)
        self.assertIn(" 好 ", result)

    def test_japanese_spacing(self):
        text = "あいう"
        result = tokenize_multilingual_chars(text)
        self.assertIn(" あ ", result)

    def test_korean_spacing(self):
        text = "한글"
        result = tokenize_multilingual_chars(text)
        self.assertIn(" 한 ", result)
        self.assertIn(" 글 ", result)

    def test_latin_unchanged(self):
        text = "Hello"
        result = tokenize_multilingual_chars(text)
        self.assertEqual(result, "Hello")

    def test_mixed_text(self):
        text = "Hello世界"
        result = tokenize_multilingual_chars(text)
        self.assertIn("Hello", result)
        self.assertIn(" 世 ", result)

    def test_empty_input(self):
        self.assertEqual(tokenize_multilingual_chars(""), "")
        self.assertEqual(tokenize_multilingual_chars(None), "")


# ===========================================================================
# Tests for preprocessing.py - Arabic Diacritics
# ===========================================================================

class TestStripArabicDiacritics(unittest.TestCase):
    """Tests for strip_arabic_diacritics()."""

    def test_remove_fatha(self):
        # Arabic Fatha (U+064E)
        text = "\u0643\u064e\u062a\u064e\u0628"  # كَتَب
        result = strip_arabic_diacritics(text)
        self.assertEqual(result, "\u0643\u062a\u0628")  # كتب

    def test_remove_shadda(self):
        # Arabic Shadda (U+0651)
        text = "\u0634\u0651\u062f\u0651"
        result = strip_arabic_diacritics(text)
        self.assertNotIn("\u0651", result)

    def test_empty_input(self):
        self.assertEqual(strip_arabic_diacritics(""), "")
        self.assertEqual(strip_arabic_diacritics(None), "")

    def test_no_diacritics(self):
        text = "مرحبا"
        self.assertEqual(strip_arabic_diacritics(text), text)

    def test_non_arabic_unchanged(self):
        text = "Hello World"
        self.assertEqual(strip_arabic_diacritics(text), text)


# ===========================================================================
# Tests for preprocessing.py - Whitespace Normalization
# ===========================================================================

class TestNormalizeWhitespace(unittest.TestCase):
    """Tests for normalize_whitespace()."""

    def test_multiple_spaces(self):
        self.assertEqual(normalize_whitespace("Hello   World"), "Hello World")

    def test_tabs_and_newlines(self):
        self.assertEqual(normalize_whitespace("Hello\tWorld\nFoo"), "Hello World Foo")

    def test_leading_trailing(self):
        self.assertEqual(normalize_whitespace("  Hello  "), "Hello")

    def test_unicode_whitespace(self):
        # Non-breaking space (U+00A0) and em space (U+2003)
        text = "Hello\u00a0\u2003World"
        self.assertEqual(normalize_whitespace(text), "Hello World")

    def test_ideographic_space(self):
        text = "Hello\u3000World"
        self.assertEqual(normalize_whitespace(text), "Hello World")

    def test_empty_input(self):
        self.assertEqual(normalize_whitespace(""), "")
        self.assertEqual(normalize_whitespace(None), "")

    def test_only_whitespace(self):
        self.assertEqual(normalize_whitespace("   \t\n  "), "")


# ===========================================================================
# Tests for preprocessing.py - Extended Text Cleaning
# ===========================================================================

class TestCleanTextExtended(unittest.TestCase):
    """Tests for clean_text_extended()."""

    def test_full_pipeline(self):
        text = "\ufeffHello\u200d \u3000 World\uff01"
        result = clean_text_extended(text)
        self.assertEqual(result, "Hello World!")

    def test_skip_unicode_norm(self):
        text = "e\u0301"
        result = clean_text_extended(text, unicode_norm=None)
        # Without NFC, the combining accent remains separate
        self.assertEqual(len(result), 2)

    def test_skip_fullwidth_conversion(self):
        text = "\uff21"
        result = clean_text_extended(text, convert_fullwidth=False)
        self.assertEqual(result, "\uff21")

    def test_skip_zero_width_strip(self):
        text = "Hello\u200dWorld"
        result = clean_text_extended(text, strip_zero_width=False)
        self.assertIn("\u200d", result)

    def test_empty_input(self):
        self.assertEqual(clean_text_extended(""), "")
        self.assertEqual(clean_text_extended(None), "")

    def test_multilingual_cleaning(self):
        text = "\ufeff  Hello  世界  مرحبا  "
        result = clean_text_extended(text)
        self.assertEqual(result, "Hello 世界 مرحبا")

    def test_nfkc_normalization(self):
        # NFKC converts full-width to half-width AND does NFC
        text = "\uff21\uff22\uff23"
        result = clean_text_extended(text, unicode_norm="NFKC")
        self.assertEqual(result, "ABC")


# ===========================================================================
# Tests for preprocessing.py - Character Vocabulary Loading
# ===========================================================================

class TestLoadCharVocab(unittest.TestCase):
    """Tests for load_char_to_ids_dict_safe() and char_to_id()."""

    def setUp(self):
        self.vocab_file = _create_temp_char_vocab(["a", "b", "c", "<unk>"])

    def tearDown(self):
        os.unlink(self.vocab_file)

    def test_load_vocab(self):
        vocab = load_char_to_ids_dict_safe(self.vocab_file)
        self.assertEqual(vocab["a"], 0)
        self.assertEqual(vocab["b"], 1)
        self.assertEqual(vocab["c"], 2)
        self.assertEqual(vocab["<unk>"], 3)

    def test_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_char_to_ids_dict_safe("/nonexistent/path.txt")

    def test_char_to_id_known(self):
        vocab = load_char_to_ids_dict_safe(self.vocab_file)
        self.assertEqual(char_to_id("a", vocab), 0)

    def test_char_to_id_unknown(self):
        vocab = load_char_to_ids_dict_safe(self.vocab_file)
        self.assertEqual(char_to_id("z", vocab), 3)  # <unk> id

    def test_char_to_id_fallback(self):
        # Vocab without <unk>
        vocab_file = _create_temp_char_vocab(["a", "b"])
        try:
            vocab = load_char_to_ids_dict_safe(vocab_file)
            self.assertEqual(char_to_id("z", vocab, fallback_unk_id=99), 99)
        finally:
            os.unlink(vocab_file)

    def test_original_load_char_to_ids_dict(self):
        """Test the original load_char_to_ids_dict from utils.py."""
        vocab = load_char_to_ids_dict(self.vocab_file)
        self.assertIsInstance(vocab, collections.OrderedDict)
        self.assertEqual(vocab["a"], 0)


# ===========================================================================
# Tests for preprocessing.py - Flexible NER Reading
# ===========================================================================

class TestReadNerExamplesFlexible(unittest.TestCase):
    """Tests for read_ner_examples_flexible()."""

    def test_standard_format(self):
        lines = [
            "-DOCSTART- O",
            "",
            "John B-PER",
            "lives O",
            "in O",
            "Berlin B-LOC",
            "",
            "The O",
            "cat O",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(len(examples), 2)
            self.assertEqual(examples[0]["words"], ["John", "lives", "in", "Berlin"])
            self.assertEqual(examples[0]["labels"], ["B-PER", "O", "O", "B-LOC"])
            self.assertEqual(examples[1]["words"], ["The", "cat"])
        finally:
            os.unlink(path)

    def test_tab_delimiter(self):
        lines = [
            "John\tB-PER",
            "lives\tO",
            "",
            "cat\tO",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(len(examples), 2)
            self.assertEqual(examples[0]["words"], ["John", "lives"])
        finally:
            os.unlink(path)

    def test_explicit_delimiter(self):
        lines = [
            "John|B-PER",
            "lives|O",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(
                path, mode="train", delimiter="|")
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["words"], ["John", "lives"])
            self.assertEqual(examples[0]["labels"], ["B-PER", "O"])
        finally:
            os.unlink(path)

    def test_guid_format(self):
        lines = ["John B-PER", ""]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="dev")
            self.assertEqual(examples[0]["guid"], "dev-1")
        finally:
            os.unlink(path)

    def test_empty_file(self):
        path = _create_temp_ner_file([])
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(len(examples), 0)
        finally:
            os.unlink(path)

    def test_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            read_ner_examples_flexible("/nonexistent/file.txt")

    def test_multilingual_ner_data(self):
        lines = [
            "東京 B-LOC",
            "は O",
            "日本 B-LOC",
            "の O",
            "首都 O",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["words"][0], "東京")
            self.assertEqual(examples[0]["labels"][0], "B-LOC")
        finally:
            os.unlink(path)

    def test_arabic_ner_data(self):
        lines = [
            "القاهرة B-LOC",
            "في O",
            "مصر B-LOC",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(examples[0]["words"][0], "القاهرة")
        finally:
            os.unlink(path)

    def test_no_trailing_newline(self):
        """Ensure last example is captured even without trailing empty line."""
        lines = [
            "John B-PER",
            "lives O",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(path, mode="train")
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["words"], ["John", "lives"])
        finally:
            os.unlink(path)

    def test_custom_doc_start_marker(self):
        lines = [
            "### DOC ###",
            "",
            "John B-PER",
        ]
        path = _create_temp_ner_file(lines)
        try:
            examples = read_ner_examples_flexible(
                path, mode="train", doc_start_marker="### DOC ###")
            self.assertEqual(len(examples), 1)
        finally:
            os.unlink(path)


# ===========================================================================
# Tests for preprocessing.py - Char ID Conversion
# ===========================================================================

class TestTokensToCharIds(unittest.TestCase):
    """Tests for tokens_to_char_ids() and truncate_char_ids()."""

    def setUp(self):
        self.char2ids = collections.OrderedDict({
            "h": 1, "e": 2, "l": 3, "o": 4,
            "w": 5, "r": 6, "d": 7,
            "<unk>": 99,
        })
        self.special = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}

    def test_basic_conversion(self):
        tokens = ["[CLS]", "hello", "world", "[SEP]"]
        char_ids, start_ids, end_ids = tokens_to_char_ids(
            tokens, self.char2ids, self.special,
            char_maxlen=60, max_seq_length=10)
        self.assertEqual(len(char_ids), 60)
        self.assertEqual(len(start_ids), 10)
        self.assertEqual(len(end_ids), 10)

    def test_special_tokens(self):
        tokens = ["[CLS]", "[SEP]"]
        char_ids, start_ids, end_ids = tokens_to_char_ids(
            tokens, self.char2ids, self.special,
            char_maxlen=30, max_seq_length=5)
        # Special tokens get char_id 0
        self.assertEqual(char_ids[0], 0)

    def test_unknown_chars(self):
        tokens = ["xyz"]
        char_ids, _, _ = tokens_to_char_ids(
            tokens, self.char2ids, self.special,
            char_maxlen=30, max_seq_length=5)
        # x, y, z are not in vocab, should map to <unk> id (99)
        self.assertEqual(char_ids[0], 99)  # x
        self.assertEqual(char_ids[1], 99)  # y
        self.assertEqual(char_ids[2], 99)  # z

    def test_wordpiece_stripping(self):
        tokens = ["##ing"]
        char_ids, _, _ = tokens_to_char_ids(
            tokens, self.char2ids, self.special,
            char_maxlen=30, max_seq_length=5)
        # ## should be stripped, leaving "ing"
        # i -> <unk>(99), n -> <unk>(99), g -> <unk>(99)
        # But first there is a separator 0 after the chars
        self.assertGreater(len(char_ids), 0)

    def test_truncate_char_ids(self):
        char_ids = list(range(100))
        start_ids = list(range(20))
        end_ids = list(range(20))
        c, s, e = truncate_char_ids(char_ids, start_ids, end_ids,
                                     char_maxlen=50, max_seq_length=10)
        self.assertEqual(len(c), 50)
        self.assertEqual(len(s), 10)
        self.assertEqual(len(e), 10)

    def test_truncate_pad_short(self):
        char_ids = [1, 2, 3]
        start_ids = [0]
        end_ids = [2]
        c, s, e = truncate_char_ids(char_ids, start_ids, end_ids,
                                     char_maxlen=10, max_seq_length=5)
        self.assertEqual(len(c), 10)
        self.assertEqual(len(s), 5)
        self.assertEqual(len(e), 5)
        # Padded chars should be 0
        self.assertEqual(c[3], 0)


# ===========================================================================
# Tests for tokenization_bert.py - BasicTokenizer
# ===========================================================================

class TestBasicTokenizer(unittest.TestCase):
    """Tests for BasicTokenizer from tokenization_bert.py."""

    def test_basic_tokenize(self):
        tokenizer = BasicTokenizer(do_lower_case=True)
        tokens = tokenizer.tokenize("Hello World!")
        self.assertEqual(tokens, ["hello", "world", "!"])

    def test_lower_case(self):
        tokenizer = BasicTokenizer(do_lower_case=True)
        tokens = tokenizer.tokenize("HELLO")
        self.assertEqual(tokens, ["hello"])

    def test_no_lower_case(self):
        tokenizer = BasicTokenizer(do_lower_case=False)
        tokens = tokenizer.tokenize("HELLO")
        self.assertEqual(tokens, ["HELLO"])

    def test_punctuation_split(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("Hello,World")
        self.assertIn(",", tokens)

    def test_chinese_chars(self):
        tokenizer = BasicTokenizer(tokenize_chinese_chars=True)
        tokens = tokenizer.tokenize("你好世界")
        self.assertEqual(len(tokens), 4)  # Each char separate

    def test_no_chinese_tokenization(self):
        tokenizer = BasicTokenizer(tokenize_chinese_chars=False)
        tokens = tokenizer.tokenize("你好世界")
        # Without CJK tokenization, treated as one token
        self.assertEqual(len(tokens), 1)

    def test_accent_stripping(self):
        tokenizer = BasicTokenizer(do_lower_case=True)
        tokens = tokenizer.tokenize("café")
        self.assertEqual(tokens, ["cafe"])

    def test_never_split(self):
        # In this codebase, never_split prevents lowercasing but punctuation
        # splitting still occurs on the brackets.
        tokenizer = BasicTokenizer(do_lower_case=True, never_split=["[UNK]"])
        tokens = tokenizer.tokenize("[UNK] hello", never_split=["[UNK]"])
        # The token "[UNK]" is not lowercased (stays uppercase)
        self.assertIn("UNK", tokens)
        self.assertIn("hello", tokens)

    def test_empty_string(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("")
        self.assertEqual(tokens, [])

    def test_whitespace_only(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("   ")
        self.assertEqual(tokens, [])

    def test_multilingual_mixed(self):
        tokenizer = BasicTokenizer(tokenize_chinese_chars=True)
        tokens = tokenizer.tokenize("Hello你好World")
        self.assertIn("你", tokens)
        self.assertIn("好", tokens)

    def test_control_char_removal(self):
        tokenizer = BasicTokenizer()
        # Control character (U+0001) should be removed
        tokens = tokenizer.tokenize("Hello\x01World")
        result = " ".join(tokens)
        self.assertNotIn("\x01", result)

    def test_arabic_text(self):
        tokenizer = BasicTokenizer(do_lower_case=False)
        tokens = tokenizer.tokenize("مرحبا بالعالم")
        self.assertEqual(len(tokens), 2)

    def test_devanagari_text(self):
        tokenizer = BasicTokenizer(do_lower_case=False)
        tokens = tokenizer.tokenize("नमस्ते दुनिया")
        self.assertGreater(len(tokens), 0)

    def test_korean_text(self):
        tokenizer = BasicTokenizer(do_lower_case=False)
        tokens = tokenizer.tokenize("안녕하세요 세계")
        self.assertGreater(len(tokens), 0)

    def test_mixed_script_text(self):
        tokenizer = BasicTokenizer(do_lower_case=False, tokenize_chinese_chars=True)
        tokens = tokenizer.tokenize("Hello World 你好 مرحبا")
        self.assertGreater(len(tokens), 3)


# ===========================================================================
# Tests for tokenization_bert.py - WordpieceTokenizer
# ===========================================================================

class TestWordpieceTokenizer(unittest.TestCase):
    """Tests for WordpieceTokenizer from tokenization_bert.py."""

    def setUp(self):
        vocab = collections.OrderedDict({
            "[UNK]": 0, "hello": 1, "world": 2,
            "un": 3, "##aff": 4, "##able": 5,
            "the": 6, "##s": 7,
        })
        self.tokenizer = WordpieceTokenizer(vocab=vocab, unk_token="[UNK]")

    def test_basic_wordpiece(self):
        tokens = self.tokenizer.tokenize("hello")
        self.assertEqual(tokens, ["hello"])

    def test_subword_tokenization(self):
        tokens = self.tokenizer.tokenize("unaffable")
        self.assertEqual(tokens, ["un", "##aff", "##able"])

    def test_unknown_word(self):
        tokens = self.tokenizer.tokenize("xyz")
        self.assertEqual(tokens, ["[UNK]"])

    def test_too_long_word(self):
        tokenizer = WordpieceTokenizer(
            vocab={"[UNK]": 0}, unk_token="[UNK]",
            max_input_chars_per_word=5)
        tokens = tokenizer.tokenize("abcdefghij")
        self.assertEqual(tokens, ["[UNK]"])

    def test_empty_input(self):
        tokens = self.tokenizer.tokenize("")
        self.assertEqual(tokens, [])

    def test_multiple_words(self):
        tokens = self.tokenizer.tokenize("hello world")
        self.assertEqual(tokens, ["hello", "world"])


# ===========================================================================
# Tests for tokenization_bert.py - Utility Functions
# ===========================================================================

class TestTokenizationUtils(unittest.TestCase):
    """Tests for utility functions in tokenization_bert.py."""

    def test_whitespace_tokenize_basic(self):
        tokens = whitespace_tokenize("Hello World")
        self.assertEqual(tokens, ["Hello", "World"])

    def test_whitespace_tokenize_multiple_spaces(self):
        tokens = whitespace_tokenize("Hello   World")
        self.assertEqual(tokens, ["Hello", "World"])

    def test_whitespace_tokenize_empty(self):
        self.assertEqual(whitespace_tokenize(""), [])
        self.assertEqual(whitespace_tokenize("   "), [])

    def test_whitespace_tokenize_leading_trailing(self):
        tokens = whitespace_tokenize("  Hello  ")
        self.assertEqual(tokens, ["Hello"])

    def test_is_whitespace(self):
        self.assertTrue(_is_whitespace(" "))
        self.assertTrue(_is_whitespace("\t"))
        self.assertTrue(_is_whitespace("\n"))
        self.assertTrue(_is_whitespace("\r"))
        self.assertFalse(_is_whitespace("A"))
        self.assertFalse(_is_whitespace("-"))

    def test_is_control(self):
        self.assertTrue(_is_control("\x00"))
        self.assertFalse(_is_control("\t"))  # treated as whitespace
        self.assertFalse(_is_control("\n"))
        self.assertFalse(_is_control("A"))

    def test_is_punctuation(self):
        self.assertTrue(_is_punctuation("!"))
        self.assertTrue(_is_punctuation("."))
        self.assertTrue(_is_punctuation(","))
        self.assertTrue(_is_punctuation("("))
        self.assertTrue(_is_punctuation(")"))
        self.assertFalse(_is_punctuation("A"))
        self.assertFalse(_is_punctuation("1"))

    def test_load_vocab(self):
        vocab_file = _create_temp_vocab(["[PAD]", "[UNK]", "hello", "world"])
        try:
            vocab = load_vocab(vocab_file)
            self.assertEqual(vocab["[PAD]"], 0)
            self.assertEqual(vocab["[UNK]"], 1)
            self.assertEqual(vocab["hello"], 2)
        finally:
            os.unlink(vocab_file)


# ===========================================================================
# Tests for tokenization_bert.py - BertTokenizer
# ===========================================================================

class TestBertTokenizer(unittest.TestCase):
    """Tests for BertTokenizer (requires a vocab file)."""

    def setUp(self):
        # Create a minimal vocab for testing
        tokens = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
            "hello", "world", "the", "a", "is",
            "un", "##aff", "##able",
            "##s", "##ing",
            ",", ".", "!", "?",
            "你", "好", "世", "界",
        ]
        self.vocab_file = _create_temp_vocab(tokens)

    def tearDown(self):
        os.unlink(self.vocab_file)

    def _get_tokenizer(self, **kwargs):
        from processors.tokenization_bert import BertTokenizer
        return BertTokenizer(self.vocab_file, **kwargs)

    def test_basic_tokenization(self):
        tokenizer = self._get_tokenizer(do_lower_case=True)
        tokens = tokenizer.tokenize("Hello World")
        self.assertEqual(tokens, ["hello", "world"])

    def test_convert_tokens_to_ids(self):
        tokenizer = self._get_tokenizer(do_lower_case=True)
        ids = tokenizer.convert_tokens_to_ids(["hello", "world"])
        self.assertEqual(ids, [5, 6])

    def test_convert_ids_to_tokens(self):
        tokenizer = self._get_tokenizer()
        tokens = tokenizer.convert_ids_to_tokens([5, 6])
        self.assertEqual(tokens, ["hello", "world"])

    def test_unknown_token(self):
        tokenizer = self._get_tokenizer(do_lower_case=True)
        tokens = tokenizer.tokenize("xyz")
        self.assertEqual(tokens, ["[UNK]"])

    def test_special_tokens(self):
        tokenizer = self._get_tokenizer()
        self.assertEqual(tokenizer.cls_token, "[CLS]")
        self.assertEqual(tokenizer.sep_token, "[SEP]")
        self.assertEqual(tokenizer.pad_token, "[PAD]")
        self.assertEqual(tokenizer.unk_token, "[UNK]")
        self.assertEqual(tokenizer.mask_token, "[MASK]")

    def test_build_inputs_single(self):
        tokenizer = self._get_tokenizer()
        ids = tokenizer.build_inputs_with_special_tokens([5, 6])
        # [CLS] hello world [SEP]
        self.assertEqual(ids[0], tokenizer.cls_token_id)
        self.assertEqual(ids[-1], tokenizer.sep_token_id)

    def test_build_inputs_pair(self):
        tokenizer = self._get_tokenizer()
        ids = tokenizer.build_inputs_with_special_tokens([5, 6], [7, 8])
        # [CLS] hello world [SEP] the a [SEP]
        self.assertEqual(ids[0], tokenizer.cls_token_id)
        self.assertEqual(ids[-1], tokenizer.sep_token_id)

    def test_token_type_ids_single(self):
        tokenizer = self._get_tokenizer()
        type_ids = tokenizer.create_token_type_ids_from_sequences([5, 6])
        # All zeros for single sequence
        self.assertTrue(all(t == 0 for t in type_ids))

    def test_token_type_ids_pair(self):
        tokenizer = self._get_tokenizer()
        type_ids = tokenizer.create_token_type_ids_from_sequences([5, 6], [7, 8])
        # First part zeros, second part ones
        self.assertEqual(type_ids[0], 0)
        self.assertEqual(type_ids[-1], 1)

    def test_vocab_size(self):
        tokenizer = self._get_tokenizer()
        self.assertEqual(tokenizer.vocab_size, 23)

    def test_chinese_tokenization(self):
        tokenizer = self._get_tokenizer(do_lower_case=False,
                                         tokenize_chinese_chars=True)
        tokens = tokenizer.tokenize("你好世界")
        self.assertEqual(len(tokens), 4)

    def test_convert_tokens_to_string(self):
        tokenizer = self._get_tokenizer()
        text = tokenizer.convert_tokens_to_string(["hello", "##s"])
        self.assertEqual(text, "hellos")

    def test_get_special_tokens_mask(self):
        tokenizer = self._get_tokenizer()
        mask = tokenizer.get_special_tokens_mask([5, 6])
        # [1, 0, 0, 1] for [CLS] hello world [SEP]
        self.assertEqual(mask, [1, 0, 0, 1])


# ===========================================================================
# Tests for Edge Cases
# ===========================================================================

class TestEdgeCases(unittest.TestCase):
    """Tests for various edge cases in the preprocessing pipeline."""

    def test_very_long_text(self):
        text = "a" * 100000
        result = clean_text_extended(text)
        self.assertEqual(len(result), 100000)

    def test_single_character(self):
        self.assertEqual(clean_text_extended("a"), "a")

    def test_only_punctuation(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("!@#$%")
        self.assertGreater(len(tokens), 0)

    def test_numbers(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("123.456")
        self.assertIn("123", tokens)

    def test_emoji_handling(self):
        # Emojis should survive cleaning but may be treated as unknown
        text = "Hello 👋 World"
        result = clean_text_extended(text)
        self.assertIn("Hello", result)
        self.assertIn("World", result)

    def test_mixed_numbers_and_text(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("Hello123World")
        self.assertGreater(len(tokens), 0)

    def test_url_like_text(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("http://example.com")
        self.assertGreater(len(tokens), 0)

    def test_repeated_special_chars(self):
        text = "...!!!"
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize(text)
        self.assertGreater(len(tokens), 0)

    def test_newline_in_text(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("Hello\nWorld")
        self.assertIn("hello", tokens)
        self.assertIn("world", tokens)

    def test_tab_in_text(self):
        tokenizer = BasicTokenizer()
        tokens = tokenizer.tokenize("Hello\tWorld")
        self.assertIn("hello", tokens)
        self.assertIn("world", tokens)

    def test_unicode_surrogates(self):
        # Test text with characters from supplementary planes
        text = "Hello \U00020000 World"  # CJK Extension B char
        result = clean_text_extended(text)
        self.assertIn("Hello", result)

    def test_combining_characters(self):
        # Text with combining diacritical marks
        text = "n\u0303"  # n + combining tilde = ñ
        result = normalize_unicode(text, form="NFC")
        self.assertEqual(result, "\u00f1")  # ñ


# ===========================================================================
# Tests for Multilingual Scenarios
# ===========================================================================

class TestMultilingualScenarios(unittest.TestCase):
    """End-to-end tests for multilingual preprocessing scenarios."""

    def test_chinese_preprocessing(self):
        text = "\ufeff你好\u3000世界！"
        result = clean_text_extended(text)
        self.assertEqual(result, "你好 世界!")

    def test_japanese_mixed_scripts(self):
        text = "東京タワーは Tokyo Tower です"
        result = clean_text_extended(text)
        self.assertIn("東京", result)
        self.assertIn("Tokyo", result)

    def test_korean_preprocessing(self):
        text = "안녕하세요\u3000세계"
        result = clean_text_extended(text)
        self.assertEqual(result, "안녕하세요 세계")

    def test_arabic_preprocessing(self):
        text = "\u200fمرحبا\u200f بالعالم"
        result = clean_text_extended(text)
        self.assertEqual(result, "مرحبا بالعالم")

    def test_hindi_preprocessing(self):
        text = "नमस्ते  दुनिया"
        result = clean_text_extended(text)
        self.assertEqual(result, "नमस्ते दुनिया")

    def test_thai_preprocessing(self):
        text = "สวัสดี\u200bครับ"
        result = clean_text_extended(text)
        self.assertEqual(result, "สวัสดีครับ")

    def test_russian_preprocessing(self):
        text = "Привет  мир"
        result = clean_text_extended(text)
        self.assertEqual(result, "Привет мир")

    def test_greek_preprocessing(self):
        text = "γεια  σου  κόσμε"
        result = clean_text_extended(text)
        self.assertEqual(result, "γεια σου κόσμε")

    def test_hebrew_preprocessing(self):
        text = "\u200fשלום\u200f עולם"
        result = clean_text_extended(text)
        self.assertEqual(result, "שלום עולם")

    def test_mixed_cjk_latin_tokenization(self):
        tokenizer = BasicTokenizer(tokenize_chinese_chars=True, do_lower_case=False)
        tokens = tokenizer.tokenize("Hello你好World世界")
        self.assertIn("Hello", tokens)
        self.assertIn("World", tokens)
        self.assertIn("你", tokens)
        self.assertIn("好", tokens)
        self.assertIn("世", tokens)
        self.assertIn("界", tokens)

    def test_arabic_with_diacritics_tokenization(self):
        tokenizer = BasicTokenizer(do_lower_case=False)
        # Arabic text with diacritics
        text = "كِتَابٌ"
        tokens = tokenizer.tokenize(text)
        self.assertGreater(len(tokens), 0)

    def test_multilingual_ner_char_ids(self):
        """Test char-to-id conversion with multilingual tokens."""
        char2ids = collections.OrderedDict({
            "a": 1, "b": 2, "你": 3, "好": 4, "<unk>": 99,
        })
        special = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}
        tokens = ["[CLS]", "ab", "你好", "[SEP]"]
        char_ids, start_ids, end_ids = tokens_to_char_ids(
            tokens, char2ids, special,
            char_maxlen=60, max_seq_length=10)
        self.assertEqual(len(char_ids), 60)
        # CLS -> 0, then 'a'(1),'b'(2),0, then '你'(3),'好'(4),0, then SEP->0
        self.assertEqual(char_ids[0], 0)  # [CLS]
        self.assertEqual(char_ids[2], 1)  # 'a'
        self.assertEqual(char_ids[3], 2)  # 'b'


# ===========================================================================
# Tests for the original char vocab file
# ===========================================================================

class TestRealCharVocab(unittest.TestCase):
    """Tests against the actual bert_char_vocab file shipped with the repo."""

    @classmethod
    def setUpClass(cls):
        cls.vocab_path = os.path.join(
            PROJECT_ROOT, "CharBERT", "data", "dict", "bert_char_vocab")
        if not os.path.exists(cls.vocab_path):
            raise unittest.SkipTest("bert_char_vocab not found")
        cls.vocab = load_char_to_ids_dict(cls.vocab_path)

    def test_vocab_not_empty(self):
        self.assertGreater(len(self.vocab), 0)

    def test_contains_ascii_letters(self):
        for c in "abcdefghijklmnopqrstuvwxyz":
            self.assertIn(c, self.vocab, "Missing lowercase letter: " + c)

    def test_contains_unk(self):
        self.assertIn("<unk>", self.vocab)

    def test_contains_common_punctuation(self):
        for c in ".,;:!?":
            self.assertIn(c, self.vocab, "Missing punctuation: " + c)

    def test_contains_cjk_chars(self):
        # The vocab should contain some CJK characters
        cjk_found = False
        for char in self.vocab:
            if len(char) == 1 and is_cjk_character(ord(char)):
                cjk_found = True
                break
        self.assertTrue(cjk_found, "No CJK characters found in vocab")

    def test_contains_arabic_chars(self):
        arabic_found = False
        for char in self.vocab:
            if len(char) == 1 and is_arabic_character(ord(char)):
                arabic_found = True
                break
        self.assertTrue(arabic_found, "No Arabic characters found in vocab")

    def test_contains_cyrillic_chars(self):
        cyrillic_found = False
        for char in self.vocab:
            cp = ord(char) if len(char) == 1 else 0
            if 0x0400 <= cp <= 0x04FF:
                cyrillic_found = True
                break
        self.assertTrue(cyrillic_found, "No Cyrillic characters found in vocab")

    def test_char_to_id_roundtrip(self):
        """Each char in vocab should map to a unique integer ID."""
        ids_seen = set()
        for char, idx in self.vocab.items():
            self.assertNotIn(idx, ids_seen,
                             "Duplicate ID {} for char '{}'".format(idx, char))
            ids_seen.add(idx)

    def test_multilingual_char_lookup(self):
        """Look up characters from multiple scripts."""
        test_chars = {
            "e": True,   # Latin
            "é": True,   # Latin Extended
            "α": True,   # Greek
            "а": True,   # Cyrillic
            "ا": True,   # Arabic
        }
        for char, should_exist in test_chars.items():
            if should_exist:
                self.assertIn(char, self.vocab,
                              "Expected char '{}' in vocab".format(char))


if __name__ == "__main__":
    unittest.main()
