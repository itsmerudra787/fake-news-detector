# Fake News Detector

A complete machine learning & NLP project combining the **Streamlit + NLTK PorterStemmer + TF-IDF + Logistic Regression** workflow (from *Building a Fake News Detection Model using Machine Learning*) with a **multi-signal stylometric & calibrated ensemble** pipeline.

It outputs both **`The News is Fake` / `The News Is Real`** and **`this is fake` / `this is authentic`**, along with confidence scores, probability breakdowns, Porter-stemmed previews, and top contributing linguistic signals.

## Features

- **Streamlit Interactive Web App (`app.py`)**:
  - Switch live between **Multi-Signal Ensemble** and **Tutorial Mode (Stemmed TF-IDF + Logistic Regression)**
  - Single-article analyzer (with optional `author`, `title`, and `article text`), sample presets, confidence bar, linguistic signal explanations, and NLP preprocessing preview
  - Batch CSV classifier & Dataset Explorer tab (upload any CSV and download predictions)
  - Sidebar model benchmarks and one-click retraining on bundled or uploaded `train.csv` datasets
- **Jupyter Notebook (`Fake_News_Detector.ipynb`)**:
  - End-to-end tutorial walkthrough covering `pandas` EDA, `PorterStemmer` + NLTK `stopwords` stemming, `TfidfVectorizer`, `train_test_split`, `LogisticRegression`, `RandomForestClassifier`, `LinearSVC`, accuracy/confusion matrix/classification report, and predictions
- **Multi-Signal NLP Pipeline**:
  - **Word N-grams (1–2)** via TF-IDF (`sublinear_tf=True`)
  - **Porter-Stemmed N-grams (1–2)** via NLTK `PorterStemmer` + English stopword removal
  - **Character N-grams (3–5)** via TF-IDF (`char_wb`) for morphological & punctuation resilience
  - **Stylometric & Credibility Extractor** (`StylometricExtractor`): uppercase/exclamation ratios, quote & numeric density, journalistic attribution cues, sensational/clickbait cues, hedging language, and urgency imperatives
- **Model Selection & Probability Calibration**:
  - Benchmarks `stemmed_tfidf_logreg`, `LogisticRegression`, calibrated `LinearSVC`, `SGDClassifier (log_loss)`, `RandomForestClassifier`, and a calibrated `VotingClassifier` soft ensemble via Stratified 5-Fold CV + unseen holdout split
- **CLI & Built-in HTTP API**:
  - Full CLI support (`train.py`, `predict.py`, and `python -m fake_news_detector.cli serve`) including `/api/predict` and `/api/health` JSON endpoints
  - Supports Kaggle `train.csv` (`author`, `title`, `text`, `label`), Kaggle `Fake.csv` / `True.csv`, and the bundled `data/news_dataset.csv`

## Project Structure

```text
fake-news-detector/
├── app.py                        # Streamlit Web UI (run with `streamlit run app.py` or `python app.py`)
├── Fake_News_Detector.ipynb      # Tutorial & benchmark Jupyter Notebook
├── predict.py                    # CLI prediction shortcut (single-shot or interactive)
├── train.py                      # Train, benchmark, and save model
├── requirements.txt
├── data/
│   └── news_dataset.csv          # Curated balanced dataset across 8 news domains
├── models/
│   ├── fake_news_model.joblib    # Multi-signal ensemble model
│   └── tutorial_logreg_model.joblib # Stemmed TF-IDF + LogisticRegression model
├── src/fake_news_detector/
│   ├── __init__.py
│   ├── preprocessing.py          # clean_text, combine_title_and_text, Porter stemming
│   ├── features.py               # TF-IDF (word, stemmed, char) + StylometricExtractor
│   ├── data_loader.py            # CSV, Kaggle train.csv (author/title/text), Fake.csv/True.csv
│   ├── model.py                  # Training, CV benchmarking, calibration, inference, explainability
│   ├── cli.py                    # train / predict / serve CLI
│   └── web.py                    # Optional zero-dependency HTTP JSON API & fallback web UI
└── tests/
    └── test_detector.py
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web UI

```bash
streamlit run app.py
# or:
python app.py
```

### 3. Train & Benchmark Models (CLI)

```bash
python train.py
# Train only the tutorial Porter-stemmed Logistic Regression pipeline:
python train.py --tutorial-only --model-out models/tutorial_logreg_model.joblib
# Or train on Kaggle train.csv / Fake.csv & True.csv:
python train.py --data train.csv
python train.py --fake-csv path/to/Fake.csv --true-csv path/to/True.csv
```

### 4. Detect Fake vs Authentic News (CLI)

```bash
python predict.py "Federal Reserve kept interest rates steady on Wednesday amid moderating inflation."
python predict.py --simple --title "SHOCKING: Miracle spice cures cancer in 48 hours!!" "Share before they delete this!"
python predict.py --author "Reuters Staff" --title "Central bank holds rates" "Officials cited stable growth."
python predict.py
```

### 5. Optional HTTP API Server

```bash
python -m fake_news_detector.cli serve --port 8000
```

### 6. Run Tests

```bash
python -m unittest discover -s tests -v
```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose **Create app**.
3. Select the repository, branch, and `app.py` as the entry point.
4. Deploy the app. Streamlit Cloud installs the packages listed in `requirements.txt`.
