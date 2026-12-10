"""Command-line interface for training and running the fake news detector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data_loader import DEFAULT_DATASET_PATH, load_csv_dataset, load_kaggle_pair
from .model import DEFAULT_MODEL_PATH, FakeNewsDetector, TrainingReport
from .web import serve_web_app


def _print_training_report(report: TrainingReport, saved_path: Path) -> None:
    print("\n=== Fake News Detector Training Summary ===")
    print(
        f"Dataset: {report.dataset_size} unique articles "
        f"({report.authentic_count} authentic, {report.fake_count} fake)"
    )
    print("\nCross-Validation Comparison:")
    for name, metrics in report.cv_results.items():
        marker = " *BEST*" if name == report.best_model_name else ""
        print(
            f"  - {name:<24} "
            f"acc={metrics['cv_accuracy']:.4f}  "
            f"f1={metrics['cv_f1']:.4f}  "
            f"roc_auc={metrics['cv_roc_auc']:.4f}{marker}"
        )

    hm = report.holdout_metrics
    print("\nUnseen Holdout Test Metrics:")
    print(
        f"  Accuracy={hm['accuracy']:.4f}  "
        f"Precision={hm['precision']:.4f}  "
        f"Recall={hm['recall']:.4f}  "
        f"F1={hm['f1']:.4f}  "
        f"ROC-AUC={hm['roc_auc']:.4f}"
    )
    print(f"  Confusion Matrix [rows=authentic,fake; cols=authentic,fake]: {hm['confusion_matrix']}")
    print(f"\n{report.classification_summary}")
    print(f"Saved trained model to: {saved_path}")


def load_or_train_detector(model_path: Path | str = DEFAULT_MODEL_PATH) -> FakeNewsDetector:
    """Load an existing model, or train on the default dataset if missing."""
    path = Path(model_path)
    if path.exists():
        return FakeNewsDetector.load(path)
    print(f"No trained model found at {path}. Training on default dataset first...", file=sys.stderr)
    detector, report = FakeNewsDetector.train(dataset_path=DEFAULT_DATASET_PATH)
    detector.save(path)
    print(
        f"Model trained ({report.best_model_name}, holdout accuracy={report.holdout_metrics['accuracy']:.2%}).",
        file=sys.stderr,
    )
    return detector


def _handle_train(args: argparse.Namespace) -> int:
    if args.fake_csv or args.true_csv:
        if not (args.fake_csv and args.true_csv):
            print("Error: --fake-csv and --true-csv must be provided together.", file=sys.stderr)
            return 2
        samples = load_kaggle_pair(
            fake_csv=args.fake_csv,
            true_csv=args.true_csv,
            text_col=args.text_col,
            title_col=args.title_col,
        )
    else:
        samples = load_csv_dataset(
            csv_path=args.data,
            text_col=args.text_col,
            title_col=args.title_col,
            label_col=args.label_col,
            author_col=args.author_col,
            positive_is_fake=not args.authentic_is_one,
        )

    detector, report = FakeNewsDetector.train(
        samples=samples,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        tutorial_only=args.tutorial_only,
    )
    saved_path = detector.save(args.model_out)
    _print_training_report(report, saved_path)
    return 0


def _print_prediction(result, simple: bool = False, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    if simple:
        print(result.verdict)
        return

    print(f"{result.verdict} ({result.tutorial_verdict})")
    print(
        f"Confidence: {result.confidence * 100:.1f}% "
        f"(fake={result.fake_probability * 100:.1f}%, "
        f"authentic={result.authentic_probability * 100:.1f}%)"
    )
    if result.top_signals:
        print("Key signals:")
        for sig in result.top_signals:
            print(f"  - {sig['feature']} -> {sig['direction']} (weight {sig['impact']:.3f})")


def _handle_predict(args: argparse.Namespace) -> int:
    detector = load_or_train_detector(args.model)

    if args.file:
        content = Path(args.file).read_text(encoding="utf-8")
        result = detector.predict(text=content, title=args.title, author=args.author)
        _print_prediction(result, simple=args.simple, as_json=args.json)
        return 0

    if args.text or args.title or args.author:
        result = detector.predict(text=args.text, title=args.title, author=args.author)
        _print_prediction(result, simple=args.simple, as_json=args.json)
        return 0

    # Interactive mode
    print("Fake News Detector (type 'exit' or 'quit' to stop)")
    while True:
        try:
            headline = input("\nHeadline (optional, press Enter to skip): ").strip()
            if headline.lower() in {"exit", "quit"}:
                break
            body = input("Article text (or paste paragraph): ").strip()
            if body.lower() in {"exit", "quit"}:
                break
            if not headline and not body:
                print("Please enter a headline or article text.")
                continue
            result = detector.predict(text=body, title=headline)
            print()
            _print_prediction(result, simple=args.simple, as_json=args.json)
        except (EOFError, KeyboardInterrupt):
            print()
            break
    return 0


def _handle_serve(args: argparse.Namespace) -> int:
    detector = load_or_train_detector(args.model)
    serve_web_app(detector=detector, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fake-news-detector",
        description="Train and run a machine learning fake news detector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train and evaluate the fake news classifier.")
    train_p.add_argument("--data", default=str(DEFAULT_DATASET_PATH), help="Path to labeled CSV dataset.")
    train_p.add_argument("--fake-csv", default=None, help="Optional Kaggle-style Fake.csv path.")
    train_p.add_argument("--true-csv", default=None, help="Optional Kaggle-style True.csv path.")
    train_p.add_argument("--title-col", default="title", help="CSV column name for article title.")
    train_p.add_argument("--text-col", default="text", help="CSV column name for article body.")
    train_p.add_argument("--author-col", default="author", help="CSV column name for article author.")
    train_p.add_argument("--label-col", default="label", help="CSV column name for label.")
    train_p.add_argument(
        "--authentic-is-one",
        action="store_true",
        help="Use if numeric label 1 represents authentic instead of fake.",
    )
    train_p.add_argument(
        "--tutorial-only",
        action="store_true",
        help="Train only the Porter-stemmed TF-IDF + Logistic Regression tutorial pipeline.",
    )
    train_p.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction.")
    train_p.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds.")
    train_p.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH), help="Output path for trained joblib model.")
    train_p.set_defaults(func=_handle_train)

    pred_p = sub.add_parser("predict", help="Classify news text as 'this is fake' or 'this is authentic'.")
    pred_p.add_argument("text", nargs="?", default="", help="News article text to verify.")
    pred_p.add_argument("--title", default="", help="Optional headline.")
    pred_p.add_argument("--author", default="", help="Optional author.")
    pred_p.add_argument("--file", default="", help="Read article text from a file.")
    pred_p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to trained joblib model.")
    pred_p.add_argument("--simple", action="store_true", help="Print only 'this is fake' or 'this is authentic'.")
    pred_p.add_argument("--json", action="store_true", help="Print JSON result.")
    pred_p.set_defaults(func=_handle_predict)

    serve_p = sub.add_parser("serve", help="Start the local web UI server.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    serve_p.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    serve_p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to trained joblib model.")
    serve_p.set_defaults(func=_handle_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
