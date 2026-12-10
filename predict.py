"""Predict whether news text is fake ('this is fake') or authentic ('this is authentic')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fake_news_detector.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
