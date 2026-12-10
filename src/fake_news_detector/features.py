"""Feature engineering combining TF-IDF n-grams and stylometric cues."""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import clean_text, stemming

_WORD_RE = re.compile(r"\b[A-Za-z0-9'-]+\b")
_ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
_DIGIT_TOKEN_RE = re.compile(r"\b\d+(?:[.,%]\d+)*%?\b")

ATTRIBUTION_CUES = (
    "according to",
    "spokesperson",
    "officials said",
    "researchers",
    "published in",
    "journal",
    "clinical trial",
    "regulators",
    "department",
    "agency",
    "confirmed",
    "reported",
    "committee",
    "audit",
    "survey",
    "study",
    "data",
    "court",
    "judge",
    "ministry",
)

SENSATIONAL_CUES = (
    "shocking",
    "bombshell",
    "exposed",
    "wake up",
    "mainstream media",
    "big pharma",
    "they don't want",
    "share before",
    "secretly",
    "unnamed",
    "unverified",
    "miracle",
    "100%",
    "banned",
    "hoax",
    "cover-up",
    "coverup",
    "anonymous",
    "suppressed",
    "viral",
    "allegedly",
    "rumor",
    "purported",
    "fabricated",
    "whistleblower",
    "insider",
    "leaked",
    "mind-control",
    "mind control",
    "overnight",
    "guaranteed",
    "globalist",
    "sheep",
)

HEDGE_CUES = (
    "however",
    "although",
    "though",
    "cautioned",
    "critics",
    "preliminary",
    "declined to comment",
    "estimated",
    "noted",
    "warned",
    "experts",
)

URGENCY_CUES = (
    "share this",
    "act now",
    "don't miss",
    "read before",
    "check your",
    "forward this",
    "stop scrolling",
    "spread the word",
    "before midnight",
    "before it disappears",
)


def _count_phrase_hits(lower_text: str, phrases: tuple[str, ...]) -> int:
    hits = 0
    for phrase in phrases:
        if " " in phrase:
            hits += lower_text.count(phrase)
        else:
            hits += len(re.findall(rf"\b{re.escape(phrase)}\b", lower_text))
    return hits


class StylometricExtractor(BaseEstimator, TransformerMixin):
    """Extract normalized stylometric and journalistic credibility features."""

    FEATURE_NAMES = (
        "exclamation_per_100_chars",
        "question_per_100_chars",
        "uppercase_word_ratio",
        "uppercase_char_ratio",
        "avg_word_length",
        "log_word_count",
        "digit_token_ratio",
        "quote_per_100_words",
        "attribution_cue_per_100_words",
        "sensational_cue_per_100_words",
        "hedge_cue_per_100_words",
        "urgency_cue_per_100_words",
    )

    def fit(self, X: Iterable[str], y: object = None) -> "StylometricExtractor":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = [self._extract_row(text or "") for text in X]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.FEATURE_NAMES, dtype=object)

    @staticmethod
    def _extract_row(raw_text: str) -> list[float]:
        text = str(raw_text)
        char_len = max(len(text), 1)
        lower_text = text.lower()

        words = _WORD_RE.findall(text)
        word_count = max(len(words), 1)
        alpha_words = _ALPHA_WORD_RE.findall(text)
        alpha_word_count = max(len(alpha_words), 1)
        alpha_chars = [ch for ch in text if ch.isalpha()]
        alpha_char_count = max(len(alpha_chars), 1)

        excl_rate = (text.count("!") / char_len) * 100.0
        quest_rate = (text.count("?") / char_len) * 100.0
        upper_word_ratio = (
            sum(1 for w in alpha_words if w.isupper()) / alpha_word_count
        )
        upper_char_ratio = (
            sum(1 for ch in alpha_chars if ch.isupper()) / alpha_char_count
        )
        avg_word_len = sum(len(w) for w in words) / word_count
        log_words = math.log1p(len(words))
        digit_ratio = len(_DIGIT_TOKEN_RE.findall(text)) / word_count
        quote_rate = ((text.count('"') + text.count("\u201c") + text.count("\u201d")) / word_count) * 100.0

        norm_factor = 100.0 / word_count
        attr_rate = _count_phrase_hits(lower_text, ATTRIBUTION_CUES) * norm_factor
        sens_rate = _count_phrase_hits(lower_text, SENSATIONAL_CUES) * norm_factor
        hedge_rate = _count_phrase_hits(lower_text, HEDGE_CUES) * norm_factor
        urgency_rate = _count_phrase_hits(lower_text, URGENCY_CUES) * norm_factor

        return [
            excl_rate,
            quest_rate,
            upper_word_ratio,
            upper_char_ratio,
            avg_word_len,
            log_words,
            digit_ratio,
            quote_rate,
            attr_rate,
            sens_rate,
            hedge_rate,
            urgency_rate,
        ]


def build_stemmed_tfidf() -> TfidfVectorizer:
    """Build Porter-stemmed TF-IDF vectorizer matching the tutorial NLP pipeline."""
    return TfidfVectorizer(
        preprocessor=stemming,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=25000,
    )


def build_feature_union() -> FeatureUnion:
    """Build combined word n-gram, Porter-stemmed, char n-gram, and stylometric features."""
    word_tfidf = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=25000,
        strip_accents="unicode",
    )
    stemmed_tfidf = build_stemmed_tfidf()
    char_tfidf = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        max_features=30000,
    )
    stylometric = Pipeline(
        steps=[
            ("extract", StylometricExtractor()),
            ("scale", StandardScaler()),
        ]
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("stemmed_tfidf", stemmed_tfidf),
            ("char_tfidf", char_tfidf),
            ("stylometric", stylometric),
        ],
        transformer_weights={
            "word_tfidf": 0.9,
            "stemmed_tfidf": 0.75,
            "char_tfidf": 0.65,
            "stylometric": 0.35,
        },
    )
