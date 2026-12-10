"""Dataset loading and validation utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .preprocessing import combine_title_and_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "news_dataset.csv"

FAKE_LABEL_ALIASES = frozenset(
    {"fake", "false", "hoax", "fabricated", "misinformation", "disinformation", "unreliable"}
)
AUTHENTIC_LABEL_ALIASES = frozenset(
    {"authentic", "real", "true", "reliable", "legitimate", "factual", "credible"}
)


@dataclass(frozen=True)
class NewsSample:
    """Single news article record."""

    title: str
    text: str
    label: int  # 0 = authentic, 1 = fake
    subject: str = ""
    author: str = ""

    @property
    def combined_text(self) -> str:
        return combine_title_and_text(self.title, self.text, self.author)


def parse_label(raw_label: str | int, positive_is_fake: bool = True) -> int:
    """Normalize string or integer labels to 0 (authentic) or 1 (fake)."""
    if isinstance(raw_label, int):
        if raw_label in (0, 1):
            return raw_label if positive_is_fake else 1 - raw_label
        raise ValueError(f"Unsupported integer label: {raw_label!r}")

    normalized = str(raw_label).strip().lower()
    if normalized in FAKE_LABEL_ALIASES:
        return 1
    if normalized in AUTHENTIC_LABEL_ALIASES:
        return 0
    if normalized in {"0", "1"}:
        val = int(normalized)
        return val if positive_is_fake else 1 - val
    raise ValueError(
        f"Unrecognized label {raw_label!r}. Expected 'fake'/'authentic' (or 'real'/'0'/'1')."
    )


def _deduplicate_samples(samples: list[NewsSample]) -> list[NewsSample]:
    seen: set[str] = set()
    unique: list[NewsSample] = []
    for sample in samples:
        key = sample.combined_text.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(sample)
    return unique


def load_csv_dataset(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    text_col: str = "text",
    title_col: str = "title",
    label_col: str = "label",
    subject_col: str = "subject",
    author_col: str = "author",
    positive_is_fake: bool = True,
) -> list[NewsSample]:
    """Load and validate a labeled CSV dataset (supports Kaggle train.csv & custom CSVs)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    samples: list[NewsSample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file is empty or missing headers: {path}")
        if label_col not in reader.fieldnames:
            raise ValueError(f"Missing label column {label_col!r} in {path}")
        if (
            text_col not in reader.fieldnames
            and title_col not in reader.fieldnames
            and author_col not in reader.fieldnames
        ):
            raise ValueError(
                f"CSV {path} must contain at least {text_col!r}, {title_col!r}, or {author_col!r}"
            )

        for row in reader:
            author = (row.get(author_col) or "").strip()
            title = (row.get(title_col) or "").strip()
            text = (row.get(text_col) or "").strip()
            if not author and not title and not text:
                continue
            raw_label = row.get(label_col)
            if raw_label is None or not str(raw_label).strip():
                continue
            label = parse_label(raw_label, positive_is_fake=positive_is_fake)
            subject = (row.get(subject_col) or "").strip()
            samples.append(
                NewsSample(title=title, text=text, label=label, subject=subject, author=author)
            )

    unique = _deduplicate_samples(samples)
    if not unique:
        raise ValueError(f"No valid records loaded from {path}")
    return unique


def load_kaggle_pair(
    fake_csv: Path | str,
    true_csv: Path | str,
    text_col: str = "text",
    title_col: str = "title",
    subject_col: str = "subject",
) -> list[NewsSample]:
    """Load Kaggle-style Fake.csv and True.csv datasets."""
    samples: list[NewsSample] = []
    for path, label in ((Path(fake_csv), 1), (Path(true_csv), 0)):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                title = (row.get(title_col) or "").strip()
                text = (row.get(text_col) or "").strip()
                if not title and not text:
                    continue
                subject = (row.get(subject_col) or "").strip()
                samples.append(
                    NewsSample(title=title, text=text, label=label, subject=subject)
                )

    unique = _deduplicate_samples(samples)
    if not unique:
        raise ValueError("No valid records loaded from Fake/True CSV pair")
    return unique
