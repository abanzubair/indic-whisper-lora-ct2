"""Consistent Unicode and punctuation normalization for Indic ASR transcripts."""

from __future__ import annotations

import re
import unicodedata

# Strip punctuation commonly inconsistent across ASR outputs & human references,
# while preserving Devanagari/Indic letters, vowel signs (matras), nukta, virama,
# digits, Latin letters, and spaces.
_STRIP_PUNCT_RE = re.compile(r"[।॥,!?;:\"'`~()\[\]{}<>/\\|@#$%^&*_+=—–\-…]+")
_MULTISPACE_RE = re.compile(r"\s+")
# Zero-width characters that silently break exact Levenshtein matching.
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def normalize_transcript(text: str, *, strip_punctuation: bool = True, lowercase: bool = True) -> str:
    """Normalize an Indic / Hinglish transcript with NFC normalization.

    Args:
        text: Raw transcript string.
        strip_punctuation: Remove punctuation marks including Devanagari danda (।, ॥).
        lowercase: Lowercase Latin tokens (no-op for caseless Indic scripts).

    Returns:
        Normalized transcript string.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH_RE.sub("", out)
    if lowercase:
        out = out.lower()
    if strip_punctuation:
        out = _STRIP_PUNCT_RE.sub(" ", out)
    out = _MULTISPACE_RE.sub(" ", out).strip()
    return out
