"""Streamlit web UI for Fake News Detector (video tutorial + multi-signal ML ensemble)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fake_news_detector.data_loader import DEFAULT_DATASET_PATH, NewsSample, parse_label  # noqa: E402
from fake_news_detector.features import StylometricExtractor  # noqa: E402
from fake_news_detector.model import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FakeNewsDetector,
)
from fake_news_detector.preprocessing import combine_title_and_text, stemming  # noqa: E402

TUTORIAL_MODEL_PATH = PROJECT_ROOT / "models" / "tutorial_logreg_model.joblib"

SAMPLE_AUTHENTIC = {
    "author": "Reuters Staff",
    "title": "Central bank keeps benchmark interest rate steady amid moderating inflation",
    "text": (
        "Monetary policymakers voted Wednesday to hold the overnight lending rate "
        "unchanged at 4.25%, citing stable employment figures and gradual easing in "
        "consumer price growth. Officials noted in their quarterly statement that "
        "future policy decisions will depend on incoming economic data."
    ),
}

SAMPLE_FAKE = {
    "author": "Anonymous Insider",
    "title": "SHOCKING LEAK: Secret global council replacing all cash with mind-control chips next Monday!!",
    "text": (
        "An unnamed insider exposed secret documents proving banks will freeze every "
        "account at midnight unless citizens accept tracking implants! Mainstream media "
        "is hiding this urgent truth. Share this post everywhere before censorship deletes it!"
    ),
}


@st.cache_resource(show_spinner="Loading Fake News Detector model...")
def get_detector(mode: str) -> FakeNewsDetector:
    """Load cached model for the chosen pipeline mode, training if not yet saved."""
    tutorial_only = mode == "tutorial"
    model_path = TUTORIAL_MODEL_PATH if tutorial_only else DEFAULT_MODEL_PATH
    if model_path.exists():
        return FakeNewsDetector.load(model_path)

    dataset_path = (
        PROJECT_ROOT / "train.csv"
        if (PROJECT_ROOT / "train.csv").exists()
        else DEFAULT_DATASET_PATH
    )
    detector, _ = FakeNewsDetector.train(
        dataset_path=dataset_path,
        tutorial_only=tutorial_only,
    )
    detector.save(model_path)
    return detector


def _dataframe_to_samples(df: pd.DataFrame) -> list[NewsSample]:
    """Convert a pandas DataFrame (train.csv or custom CSV) into NewsSample objects."""
    df_clean = df.fillna(" ")
    if "label" not in df_clean.columns:
        raise ValueError("Uploaded CSV must contain a 'label' column.")

    samples: list[NewsSample] = []
    for row in df_clean.to_dict(orient="records"):
        author = str(row.get("author", "") or "").strip()
        title = str(row.get("title", "") or "").strip()
        text = str(row.get("text", "") or "").strip()
        if not (author or title or text):
            continue
        raw_label = row.get("label")
        if raw_label is None or str(raw_label).strip() == "":
            continue
        label = parse_label(str(raw_label))
        subject = str(row.get("subject", "") or "").strip()
        samples.append(
            NewsSample(title=title, text=text, label=label, subject=subject, author=author)
        )
    if not samples:
        raise ValueError("No valid labeled rows found in CSV.")
    return samples


def _render_sidebar(mode_label: str, mode_key: str) -> FakeNewsDetector:
    st.sidebar.header("Model Configuration")
    detector = get_detector(mode_key)
    report = detector.training_report

    st.sidebar.markdown(f"**Active Mode:** `{mode_label}`")
    st.sidebar.markdown(f"**Selected Estimator:** `{detector.model_name}`")

    if report is not None:
        hm = report.holdout_metrics
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Holdout Accuracy", f"{hm['accuracy']:.1%}")
        col2.metric("ROC-AUC", f"{hm['roc_auc']:.3f}")
        col3, col4 = st.sidebar.columns(2)
        col3.metric("F1 Score", f"{hm['f1']:.3f}")
        col4.metric("Dataset Rows", f"{report.dataset_size}")

        with st.sidebar.expander("Cross-Validation Benchmarks"):
            cv_df = pd.DataFrame.from_dict(report.cv_results, orient="index")
            cv_df.index.name = "Model"
            st.dataframe(cv_df.style.format("{:.4f}"), use_container_width=True)

    st.sidebar.divider()
    st.sidebar.subheader("Retrain Model")
    uploaded_train = st.sidebar.file_uploader(
        "Optional training CSV (train.csv format)",
        type=["csv"],
        key="train_csv_uploader",
    )
    if st.sidebar.button("Retrain Active Pipeline", use_container_width=True):
        tutorial_only = mode_key == "tutorial"
        target_path = TUTORIAL_MODEL_PATH if tutorial_only else DEFAULT_MODEL_PATH
        with st.spinner("Training and benchmarking models..."):
            if uploaded_train is not None:
                df_up = pd.read_csv(uploaded_train)
                samples = _dataframe_to_samples(df_up)
                new_detector, _ = FakeNewsDetector.train(
                    samples=samples,
                    tutorial_only=tutorial_only,
                )
            else:
                new_detector, _ = FakeNewsDetector.train(
                    dataset_path=DEFAULT_DATASET_PATH,
                    tutorial_only=tutorial_only,
                )
            new_detector.save(target_path)
            get_detector.clear()
        st.sidebar.success(f"Retrained and saved `{new_detector.model_name}`.")
        st.rerun()

    return detector


def _init_session_state() -> None:
    for key in ("author_input", "title_input", "text_input"):
        if key not in st.session_state:
            st.session_state[key] = ""


def _fill_sample(sample: dict[str, str]) -> None:
    st.session_state["author_input"] = sample["author"]
    st.session_state["title_input"] = sample["title"]
    st.session_state["text_input"] = sample["text"]


def _clear_inputs() -> None:
    st.session_state["author_input"] = ""
    st.session_state["title_input"] = ""
    st.session_state["text_input"] = ""


def _render_prediction_tab(detector: FakeNewsDetector) -> None:
    b1, b2, b3 = st.columns([1, 1, 1])
    b1.button("Sample Authentic", on_click=_fill_sample, args=(SAMPLE_AUTHENTIC,), use_container_width=True)
    b2.button("Sample Fake", on_click=_fill_sample, args=(SAMPLE_FAKE,), use_container_width=True)
    b3.button("Clear", on_click=_clear_inputs, use_container_width=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        author = st.text_input("Author (optional)", key="author_input", placeholder="e.g. Reuters Staff")
    with c2:
        title = st.text_input("Headline / Title (optional)", key="title_input", placeholder="Enter news headline...")

    article_text = st.text_area(
        "Enter news Article",
        key="text_input",
        height=170,
        placeholder="Paste news article or claim here...",
    )

    if st.button("Analyze News", type="primary"):
        combined = combine_title_and_text(title=title, text=article_text, author=author)
        if not combined:
            st.warning("Please enter a news article, headline, or author.")
            return

        result = detector.predict(text=article_text, title=title, author=author)

        st.divider()
        if result.label == "fake":
            st.error(f"### {result.tutorial_verdict}  (`{result.verdict}`)")
        else:
            st.success(f"### {result.tutorial_verdict}  (`{result.verdict}`)")

        st.progress(min(max(result.confidence, 0.0), 1.0))

        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{result.confidence * 100:.1f}%")
        m2.metric("Fake Probability", f"{result.fake_probability * 100:.1f}%")
        m3.metric("Authentic Probability", f"{result.authentic_probability * 100:.1f}%")

        if result.top_signals:
            st.subheader("Top Linguistic Signals")
            sig_df = pd.DataFrame(result.top_signals)
            sig_df.columns = ["Feature", "Leaning", "Impact"]
            st.dataframe(sig_df, use_container_width=True, hide_index=True)

        with st.expander("NLP Preprocessing & Stylometric Breakdown"):
            st.markdown("**Porter-Stemmed Text (`stemming` pipeline):**")
            st.code(stemming(combined) or "(empty after stopword removal)", language="text")

            extractor = StylometricExtractor()
            stylo_vals = extractor.transform([combined])[0]
            stylo_df = pd.DataFrame(
                {
                    "Stylometric Feature": list(StylometricExtractor.FEATURE_NAMES),
                    "Value": [round(float(v), 4) for v in stylo_vals],
                }
            )
            st.dataframe(stylo_df, use_container_width=True, hide_index=True)


def _render_batch_and_data_tab(detector: FakeNewsDetector) -> None:
    st.subheader("Batch CSV Classification")
    batch_file = st.file_uploader(
        "Upload a CSV with 'title', 'text', and optional 'author' columns",
        type=["csv"],
        key="batch_csv_uploader",
    )
    if batch_file is not None:
        batch_df = pd.read_csv(batch_file).fillna("")
        results = []
        for row in batch_df.to_dict(orient="records"):
            author = str(row.get("author", "") or "")
            title = str(row.get("title", "") or "")
            text = str(row.get("text", "") or "")
            if not (author.strip() or title.strip() or text.strip()):
                results.append(
                    {"verdict": "skipped", "tutorial_verdict": "skipped", "confidence": 0.0}
                )
                continue
            pred = detector.predict(text=text, title=title, author=author)
            results.append(
                {
                    "verdict": pred.verdict,
                    "tutorial_verdict": pred.tutorial_verdict,
                    "confidence": pred.confidence,
                    "fake_probability": pred.fake_probability,
                }
            )
        out_df = pd.concat([batch_df, pd.DataFrame(results)], axis=1)
        st.dataframe(out_df, use_container_width=True)
        st.download_button(
            "Download Predictions CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="fake_news_predictions.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("Bundled Dataset Explorer")
    if DEFAULT_DATASET_PATH.exists():
        ds_df = pd.read_csv(DEFAULT_DATASET_PATH)
        c1, c2 = st.columns(2)
        c1.write(f"**Rows:** {len(ds_df)} | **Columns:** {', '.join(ds_df.columns)}")
        c2.bar_chart(ds_df["label"].value_counts())
        st.dataframe(ds_df.head(20), use_container_width=True)


def render_app() -> None:
    st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
    _init_session_state()

    st.title("Fake News Detector")
    st.caption(
        "Combines NLTK Porter stemming + TF-IDF + Logistic Regression (video tutorial pipeline) "
        "with multi-signal word/character n-grams, stylometric credibility cues, and calibrated model selection."
    )

    mode_options = {
        "Multi-Signal Ensemble (Recommended)": "ensemble",
        "Tutorial Mode (Stemmed TF-IDF + Logistic Regression)": "tutorial",
    }
    selected_label = st.sidebar.radio("Pipeline Mode", list(mode_options.keys()))
    mode_key = mode_options[selected_label]

    detector = _render_sidebar(selected_label, mode_key)

    tab_single, tab_batch = st.tabs(["Single Article Analyzer", "Batch CSV & Dataset Explorer"])
    with tab_single:
        _render_prediction_tab(detector)
    with tab_batch:
        _render_batch_and_data_tab(detector)


if __name__ == "__main__":
    if not st.runtime.exists():
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(stcli.main())
    render_app()
