# coding=utf-8
# Copyright 2024 CharBERT Extension Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Extended preprocessing utilities for multilingual CharBERT.

Provides robust text normalization, multilingual character detection,
and edge-case handling for the CharBERT preprocessing pipeline.
"""

from __future__ import absolute_import, division, print_function, unicode_literals

import collections
import logging
import os
import re
import unicodedata

logger = logging.getLogger(__name__)

# Zero-width and invisible characters to strip
_ZERO_WIDTH_CHARS = set([
    "\u200b",  # Zero Width Space
    "\u200c",  # Zero Width Non-Joiner
    "\u200d",  # Zero Width Joiner
    "\ufeff",  # Byte Order Mark / Zero Width No-Break Space
    "\u200e",  # Left-to-Right Mark
    "\u200f",  # Right-to-Left Mark
    "\u00ad",  # Soft Hyphen
    "\u2060",  # Word Joiner
    "\u2061",  # Function Application
    "\u2062",  # Invisible Times
    "\u2063",  # Invisible Separator
    "\u2064",  # Invisible Plus
    "\u034f",  # Combining Grapheme Joiner
    "\u061c",  # Arabic Letter Mark
    "\u180e",  # Mongolian Vowel Separator
    "\u202a",  # Left-to-Right Embedding
    "\u202b",  # Right-to-Left Embedding
    "\u202c",  # Pop Directional Formatting
    "\u202d",  # Left-to-Right Override
    "\u202e",  # Right-to-Left Override
    "\u2066",  # Left-to-Right Isolate
    "\u2067",  # Right-to-Left Isolate
    "\u2068",  # First Strong Isolate
    "\u2069",  # Pop Directional Isolate
])

# Unicode script ranges for multilingual detection
_SCRIPT_RANGES = {
    "Latin": [
        (0x0041, 0x024F),   # Basic Latin + Latin Extended-A/B
        (0x1E00, 0x1EFF),   # Latin Extended Additional
        (0x2C60, 0x2C7F),   # Latin Extended-C
        (0xA720, 0xA7FF),   # Latin Extended-D
    ],
    "Arabic": [
        (0x0600, 0x06FF),   # Arabic
        (0x0750, 0x077F),   # Arabic Supplement
        (0x08A0, 0x08FF),   # Arabic Extended-A
        (0xFB50, 0xFDFF),   # Arabic Presentation Forms-A
        (0xFE70, 0xFEFF),   # Arabic Presentation Forms-B
    ],
    "Devanagari": [
        (0x0900, 0x097F),   # Devanagari
        (0xA8E0, 0xA8FF),   # Devanagari Extended
    ],
    "CJK": [
        (0x4E00, 0x9FFF),   # CJK Unified Ideographs
        (0x3400, 0x4DBF),   # CJK Extension A
        (0x20000, 0x2A6DF), # CJK Extension B
        (0x2A700, 0x2B73F), # CJK Extension C
        (0x2B740, 0x2B81F), # CJK Extension D
        (0x2B820, 0x2CEAF), # CJK Extension E
        (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
        (0x2F800, 0x2FA1F), # CJK Compatibility Ideographs Supplement
    ],
    "Hiragana": [
        (0x3040, 0x309F),   # Hiragana
    ],
    "Katakana": [
        (0x30A0, 0x30FF),   # Katakana
        (0x31F0, 0x31FF),   # Katakana Phonetic Extensions
        (0xFF65, 0xFF9F),   # Halfwidth Katakana
    ],
    "Hangul": [
        (0xAC00, 0xD7AF),   # Hangul Syllables
        (0x1100, 0x11FF),   # Hangul Jamo
        (0x3130, 0x318F),   # Hangul Compatibility Jamo
        (0xA960, 0xA97F),   # Hangul Jamo Extended-A
        (0xD7B0, 0xD7FF),   # Hangul Jamo Extended-B
    ],
    "Thai": [
        (0x0E00, 0x0E7F),   # Thai
    ],
    "Cyrillic": [
        (0x0400, 0x04FF),   # Cyrillic
        (0x0500, 0x052F),   # Cyrillic Supplement
        (0x2DE0, 0x2DFF),   # Cyrillic Extended-A
        (0xA640, 0xA69F),   # Cyrillic Extended-B
    ],
    "Greek": [
        (0x0370, 0x03FF),   # Greek and Coptic
        (0x1F00, 0x1FFF),   # Greek Extended
    ],
    "Hebrew": [
        (0x0590, 0x05FF),   # Hebrew
        (0xFB1D, 0xFB4F),   # Hebrew Presentation Forms
    ],
}


def normalize_unicode(text, form="NFC"):
    """Normalize text to a standard Unicode form.

    Args:
        text: Input text string.
        form: Unicode normalization form. One of 'NFC', 'NFKC', 'NFD', 'NFKD'.

    Returns:
        Normalized text string, or empty string if input is None/empty.
    """
    if not text:
        return ""
    if form not in ("NFC", "NFKC", "NFD", "NFKD"):
        raise ValueError("form must be one of 'NFC', 'NFKC', 'NFD', 'NFKD', got '{}'".format(form))
    return unicodedata.normalize(form, text)


def strip_zero_width_chars(text):
    """Remove zero-width and invisible Unicode characters from text.

    Removes characters like ZWJ, ZWNJ, BOM, directional marks, etc.
    that can interfere with tokenization.

    Args:
        text: Input text string.

    Returns:
        Cleaned text string, or empty string if input is None/empty.
    """
    if not text:
        return ""
    return "".join(ch for ch in text if ch not in _ZERO_WIDTH_CHARS)


def fullwidth_to_halfwidth(text):
    """Convert full-width characters to half-width equivalents.

    Handles full-width ASCII variants (U+FF01-U+FF5E) and the
    full-width space (U+3000). Common in CJK text.

    Args:
        text: Input text string.

    Returns:
        Text with full-width characters converted to half-width.
    """
    if not text:
        return ""
    output = []
    for char in text:
        cp = ord(char)
        # Full-width ASCII variants (！ to ～)
        if 0xFF01 <= cp <= 0xFF5E:
            output.append(chr(cp - 0xFEE0))
        # Full-width space (　) -> regular space
        elif cp == 0x3000:
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def is_cjk_character(cp):
    """Check if a codepoint is a CJK character (extended version).

    Extends the original CharBERT CJK detection to include additional
    CJK blocks, Hiragana, Katakana, and CJK compatibility characters.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is a CJK character.
    """
    if ((cp >= 0x4E00 and cp <= 0x9FFF) or
            (cp >= 0x3400 and cp <= 0x4DBF) or
            (cp >= 0x20000 and cp <= 0x2A6DF) or
            (cp >= 0x2A700 and cp <= 0x2B73F) or
            (cp >= 0x2B740 and cp <= 0x2B81F) or
            (cp >= 0x2B820 and cp <= 0x2CEAF) or
            (cp >= 0xF900 and cp <= 0xFAFF) or
            (cp >= 0x2F800 and cp <= 0x2FA1F) or
            # CJK Radicals Supplement
            (cp >= 0x2E80 and cp <= 0x2EFF) or
            # Kangxi Radicals
            (cp >= 0x2F00 and cp <= 0x2FDF) or
            # CJK Symbols and Punctuation
            (cp >= 0x3000 and cp <= 0x303F) or
            # CJK Strokes
            (cp >= 0x31C0 and cp <= 0x31EF) or
            # Enclosed CJK Letters and Months
            (cp >= 0x3200 and cp <= 0x32FF) or
            # CJK Compatibility
            (cp >= 0x3300 and cp <= 0x33FF)):
        return True
    return False


def is_japanese_character(cp):
    """Check if a codepoint is a Japanese-specific character.

    Covers Hiragana, Katakana, and Katakana Phonetic Extensions.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is a Japanese character.
    """
    if ((cp >= 0x3040 and cp <= 0x309F) or   # Hiragana
            (cp >= 0x30A0 and cp <= 0x30FF) or   # Katakana
            (cp >= 0x31F0 and cp <= 0x31FF) or   # Katakana Phonetic Extensions
            (cp >= 0xFF65 and cp <= 0xFF9F)):     # Halfwidth Katakana
        return True
    return False


def is_korean_character(cp):
    """Check if a codepoint is a Korean character.

    Covers Hangul Syllables, Jamo, and Compatibility Jamo.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is a Korean character.
    """
    if ((cp >= 0xAC00 and cp <= 0xD7AF) or   # Hangul Syllables
            (cp >= 0x1100 and cp <= 0x11FF) or   # Hangul Jamo
            (cp >= 0x3130 and cp <= 0x318F) or   # Hangul Compatibility Jamo
            (cp >= 0xA960 and cp <= 0xA97F) or   # Hangul Jamo Extended-A
            (cp >= 0xD7B0 and cp <= 0xD7FF)):    # Hangul Jamo Extended-B
        return True
    return False


def is_thai_character(cp):
    """Check if a codepoint is a Thai character.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is a Thai character.
    """
    return 0x0E00 <= cp <= 0x0E7F


def is_arabic_character(cp):
    """Check if a codepoint is an Arabic character.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is an Arabic character.
    """
    if ((cp >= 0x0600 and cp <= 0x06FF) or   # Arabic
            (cp >= 0x0750 and cp <= 0x077F) or   # Arabic Supplement
            (cp >= 0x08A0 and cp <= 0x08FF) or   # Arabic Extended-A
            (cp >= 0xFB50 and cp <= 0xFDFF) or   # Arabic Presentation Forms-A
            (cp >= 0xFE70 and cp <= 0xFEFF)):    # Arabic Presentation Forms-B
        return True
    return False


def is_devanagari_character(cp):
    """Check if a codepoint is a Devanagari character.

    Args:
        cp: Unicode codepoint (integer).

    Returns:
        True if the codepoint is a Devanagari character.
    """
    if ((cp >= 0x0900 and cp <= 0x097F) or   # Devanagari
            (cp >= 0xA8E0 and cp <= 0xA8FF)):    # Devanagari Extended
        return True
    return False


def detect_scripts(text):
    """Detect which Unicode scripts are present in the text.

    Args:
        text: Input text string.

    Returns:
        A set of script names found in the text (e.g., {'Latin', 'Arabic'}).
        Returns empty set if text is None/empty.
    """
    if not text:
        return set()
    scripts = set()
    for char in text:
        cp = ord(char)
        for script_name, ranges in _SCRIPT_RANGES.items():
            for start, end in ranges:
                if start <= cp <= end:
                    scripts.add(script_name)
                    break
    return scripts


def is_mixed_script(text):
    """Check if text contains characters from multiple scripts.

    Useful for detecting mixed-language text that may need special
    tokenization handling.

    Args:
        text: Input text string.

    Returns:
        True if text contains characters from 2 or more scripts.
    """
    scripts = detect_scripts(text)
    return len(scripts) >= 2


def tokenize_multilingual_chars(text):
    """Add whitespace around characters that should be individually tokenized.

    Extends CJK tokenization to also handle Japanese Hiragana/Katakana
    and Korean Hangul characters by adding spaces around them.

    Args:
        text: Input text string.

    Returns:
        Text with spaces inserted around CJK/Japanese/Korean characters.
    """
    if not text:
        return ""
    output = []
    for char in text:
        cp = ord(char)
        if is_cjk_character(cp) or is_japanese_character(cp) or is_korean_character(cp):
            output.append(" ")
            output.append(char)
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def strip_arabic_diacritics(text):
    """Remove Arabic diacritical marks (tashkeel) from text.

    Strips harakat (short vowels), shadda, sukun, and other
    Arabic diacritics that may not be needed for tokenization.

    Args:
        text: Input text string.

    Returns:
        Text with Arabic diacritics removed.
    """
    if not text:
        return ""
    # Arabic diacritics range: U+064B to U+0652, plus U+0670
    arabic_diacritics = re.compile(r"[\u064B-\u0652\u0670]")
    return arabic_diacritics.sub("", text)


def normalize_whitespace(text):
    """Normalize all types of whitespace to single regular spaces.

    Handles various Unicode whitespace characters, multiple consecutive
    spaces, and leading/trailing whitespace.

    Args:
        text: Input text string.

    Returns:
        Text with normalized whitespace.
    """
    if not text:
        return ""
    # Replace all Unicode whitespace with regular space
    text = re.sub(r"[\s\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", text)
    return text.strip()


def clean_text_extended(text, unicode_norm="NFC", strip_zero_width=True,
                        convert_fullwidth=True, normalize_ws=True):
    """Comprehensive text cleaning for multilingual preprocessing.

    Applies multiple cleaning steps in a sensible order:
    1. Unicode normalization
    2. Zero-width character removal
    3. Full-width to half-width conversion
    4. Whitespace normalization

    Args:
        text: Input text string.
        unicode_norm: Unicode normalization form (default 'NFC'). Set to None to skip.
        strip_zero_width: Whether to remove zero-width characters.
        convert_fullwidth: Whether to convert full-width to half-width.
        normalize_ws: Whether to normalize whitespace.

    Returns:
        Cleaned text string. Returns empty string if input is None/empty.
    """
    if not text:
        return ""

    if unicode_norm is not None:
        text = normalize_unicode(text, form=unicode_norm)

    if strip_zero_width:
        text = strip_zero_width_chars(text)

    if convert_fullwidth:
        text = fullwidth_to_halfwidth(text)

    if normalize_ws:
        text = normalize_whitespace(text)

    return text


def load_char_to_ids_dict_safe(char_vocab_file, fallback_unk_id=0):
    """Safely load a character vocabulary file into a dictionary.

    Enhanced version of load_char_to_ids_dict with better error handling.

    Args:
        char_vocab_file: Path to the character vocabulary file.
        fallback_unk_id: ID to use for unknown characters if <unk> is not
            in the vocabulary (default 0).

    Returns:
        An OrderedDict mapping characters to integer IDs.

    Raises:
        FileNotFoundError: If the vocabulary file doesn't exist.
    """
    if not os.path.isfile(char_vocab_file):
        raise FileNotFoundError(
            "Character vocabulary file not found: '{}'".format(char_vocab_file))

    vocab = collections.OrderedDict()
    with open(char_vocab_file, "r", encoding="utf-8") as reader:
        chars = reader.readlines()
    for index, char in enumerate(chars):
        char = char.rstrip("\n")
        vocab[char] = index

    if "<unk>" not in vocab:
        logger.warning(
            "No <unk> token in char vocab '%s'. "
            "Unknown characters will map to ID %d.",
            char_vocab_file, fallback_unk_id)

    return vocab


def char_to_id(char, char2ids_dict, fallback_unk_id=0):
    """Convert a single character to its vocabulary ID.

    Args:
        char: A single character string.
        char2ids_dict: Dictionary mapping characters to IDs.
        fallback_unk_id: ID to return for characters not in the vocabulary
            and when <unk> is also not in the vocabulary.

    Returns:
        Integer ID for the character.
    """
    if char in char2ids_dict:
        return char2ids_dict[char]
    return char2ids_dict.get("<unk>", fallback_unk_id)


def read_ner_examples_flexible(file_path, mode="train", delimiter=None,
                               word_column=0, label_column=-1,
                               doc_start_marker="-DOCSTART-",
                               encoding="utf-8"):
    """Read NER/POS examples with flexible format handling.

    Supports various delimiter formats (tab, space, auto-detect),
    configurable column indices, and robust error handling for
    malformed lines.

    Args:
        file_path: Path to the data file.
        mode: Dataset split name (e.g., 'train', 'dev', 'test').
        delimiter: Column delimiter. None for auto-detect (tries tab, then space).
        word_column: Column index for the word (default 0).
        label_column: Column index for the label (default -1, i.e. last column).
        doc_start_marker: Document boundary marker string.
        encoding: File encoding (default 'utf-8').

    Returns:
        A list of dicts with keys 'guid', 'words', and 'labels'.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError("Data file not found: '{}'".format(file_path))

    guid_index = 1
    examples = []
    words = []
    labels = []
    skipped_lines = 0

    with open(file_path, encoding=encoding) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip("\n\r")

            # Detect document boundaries or empty lines
            if line.startswith(doc_start_marker) or line.strip() == "":
                if words:
                    examples.append({
                        "guid": "{}-{}".format(mode, guid_index),
                        "words": words,
                        "labels": labels,
                    })
                    guid_index += 1
                    words = []
                    labels = []
                continue

            # Auto-detect delimiter
            if delimiter is not None:
                splits = line.split(delimiter)
            elif "\t" in line:
                splits = line.split("\t")
            else:
                splits = line.split()

            if len(splits) == 0:
                continue

            # Extract word
            try:
                word = splits[word_column].strip()
            except IndexError:
                skipped_lines += 1
                logger.warning(
                    "Skipping malformed line %d in %s: '%s'",
                    line_num, file_path, line[:100])
                continue

            if not word:
                continue

            words.append(word)

            # Extract label
            try:
                label = splits[label_column].strip()
            except IndexError:
                label = "O"
            labels.append(label)

    # Don't forget the last example
    if words:
        examples.append({
            "guid": "{}-{}".format(mode, guid_index),
            "words": words,
            "labels": labels,
        })

    if skipped_lines > 0:
        logger.warning(
            "Skipped %d malformed lines in %s", skipped_lines, file_path)

    return examples


def truncate_char_ids(char_ids, start_ids, end_ids, char_maxlen, max_seq_length):
    """Truncate and pad character-level IDs to fixed lengths.

    Ensures char_ids has length char_maxlen, and start_ids/end_ids
    have length max_seq_length. Handles edge cases where the char
    sequence overflows the maximum length.

    Args:
        char_ids: List of character IDs.
        start_ids: List of start position indices.
        end_ids: List of end position indices.
        char_maxlen: Maximum character sequence length.
        max_seq_length: Maximum token sequence length.

    Returns:
        Tuple of (char_ids, start_ids, end_ids) all properly sized.
    """
    # Truncate or pad char_ids
    if len(char_ids) > char_maxlen:
        char_ids = char_ids[:char_maxlen]
    else:
        pad_len = char_maxlen - len(char_ids)
        char_ids = char_ids + [0] * pad_len

    # Pad start_ids and end_ids
    while len(start_ids) < max_seq_length:
        start_ids.append(char_maxlen - 1)
    while len(end_ids) < max_seq_length:
        end_ids.append(char_maxlen - 1)

    # Truncate if needed
    start_ids = start_ids[:max_seq_length]
    end_ids = end_ids[:max_seq_length]

    return char_ids, start_ids, end_ids


def tokens_to_char_ids(tokens, char2ids_dict, special_tokens, char_maxlen,
                        max_seq_length):
    """Convert a list of tokens to character-level IDs with position tracking.

    This is a refactored, reusable version of the char-id conversion logic
    found in utils_ner.py and utils_pos.py.

    Args:
        tokens: List of token strings.
        char2ids_dict: Dictionary mapping characters to IDs.
        special_tokens: Set of special token strings (e.g., [CLS], [SEP], [PAD]).
        char_maxlen: Maximum character sequence length.
        max_seq_length: Maximum token sequence length.

    Returns:
        Tuple of (char_ids, start_ids, end_ids).
    """
    char_ids = []
    start_ids = []
    end_ids = []

    for token in tokens:
        if len(char_ids) >= char_maxlen:
            break

        stripped_token = token.strip("##")

        if stripped_token in special_tokens:
            start_ids.append(len(char_ids))
            end_ids.append(len(char_ids))
            char_ids.append(0)
        else:
            for char_idx, c in enumerate(stripped_token):
                if len(char_ids) >= char_maxlen:
                    break

                if char_idx == 0:
                    start_ids.append(len(char_ids))
                if char_idx == len(stripped_token) - 1:
                    end_ids.append(len(char_ids))

                char_ids.append(char_to_id(c, char2ids_dict))

        if len(char_ids) < char_maxlen:
            char_ids.append(0)

    return truncate_char_ids(char_ids, start_ids, end_ids,
                             char_maxlen, max_seq_length)
