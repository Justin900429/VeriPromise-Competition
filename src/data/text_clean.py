"""Text cleaning for ESG paragraphs before tokenization."""

from __future__ import annotations

import re
from functools import lru_cache

# Markdown artifacts found in ~7 training samples (PDF-to-text artefacts)
_BOLD_RE    = re.compile(r'\*{1,2}([^*\n]*)\*{1,2}')
_BULLET_RE  = re.compile(r'^\s*[*\-]\s+', re.MULTILINE)
_BR_RE      = re.compile(r'<br\s*/?>', re.IGNORECASE)
_PIPE_RE    = re.compile(r'\s*\|\s*')

# Whitespace (covers 123+ samples with extra spaces from PDF extraction)
_SPACES_RE  = re.compile(r'[ \t　]+')   # space, tab, fullwidth space
_NEWLINE_RE = re.compile(r'\n{2,}')


def _fw_to_half(m: re.Match) -> str:
    return chr(ord(m.group()) - 0xFEE0)


# Fullwidth digits 0-9 (U+FF10–U+FF19) and ASCII punctuation/letters (U+FF01–U+FF5E)
# Chinese punctuation (，。、「」…) lives outside this range and is left untouched.
_FW_RE = re.compile(r'[！-～]')


def strip_markdown(text: str) -> str:
    text = _BR_RE.sub(' ', text)
    text = _BOLD_RE.sub(r'\1', text)   # **word** or *word* → word
    text = _BULLET_RE.sub('', text)    # leading bullet markers
    text = _PIPE_RE.sub(' ', text)     # table pipe separators
    return text


def normalize_fullwidth(text: str) -> str:
    """Fullwidth ASCII/digits → halfwidth; Chinese punctuation unchanged."""
    return _FW_RE.sub(_fw_to_half, text)


def collapse_whitespace(text: str) -> str:
    text = _SPACES_RE.sub(' ', text)
    text = _NEWLINE_RE.sub('\n', text)
    return text.strip()


def clean_text(text: str) -> str:
    text = strip_markdown(text)
    text = normalize_fullwidth(text)
    text = collapse_whitespace(text)
    return text


@lru_cache(maxsize=8192)
def clean_text_cached(text: str) -> str:
    """Cached version — avoids re-cleaning the same text across CV folds."""
    return clean_text(text)
