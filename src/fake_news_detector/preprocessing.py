"""Text preprocessing helpers for fake news detection."""

from __future__ import annotations

import html
import re
from functools import lru_cache

from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_REPEAT_RE = re.compile(r"([!?])\1{2,}")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z]")

_CHAR_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)

_STEMMER = PorterStemmer()


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords, falling back to scikit-learn stopwords if unavailable."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError:
        return frozenset(ENGLISH_STOP_WORDS)


def combine_title_and_text(
    title: str | None = None,
    text: str | None = None,
    author: str | None = None,
) -> str:
    """Combine optional author, article title, and body into a single input string."""
    clean_author = (author or "").strip()
    clean_title = (title or "").strip()
    clean_body = (text or "").strip()

    parts: list[str] = []
    if clean_author:
        parts.append(clean_author)
    if clean_title and clean_body:
        if clean_title.endswith((".", "!", "?", ":")):
            parts.append(f"{clean_title} {clean_body}")
        else:
            parts.append(f"{clean_title}. {clean_body}")
    elif clean_title or clean_body:
        parts.append(clean_title or clean_body)
    return " ".join(parts)


def stemming(content: str) -> str:
    """Apply regex cleaning, stopword removal, and Porter stemming (tutorial NLP pipeline)."""
    if not content:
        return ""
    stop_words = get_stopwords()
    cleaned = _HTML_TAG_RE.sub(" ", html.unescape(str(content)))
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned).lower()
    words = cleaned.split()
    stemmed = [_STEMMER.stem(word) for word in words if word not in stop_words]
    return " ".join(stemmed)


def clean_text(raw_text: str) -> str:
    """Normalize raw article text for n-gram vectorization."""
    if not raw_text:
        return ""
    text = html.unescape(str(raw_text)).translate(_CHAR_TRANSLATION)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" __url__ ", text)
    text = _EMAIL_RE.sub(" __email__ ", text)
    text = _PUNCT_REPEAT_RE.sub(r"\1", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.lower()
