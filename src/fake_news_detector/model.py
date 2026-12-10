"""Training, evaluation, persistence, and inference for FakeNewsDetector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_loader import DEFAULT_DATASET_PATH, NewsSample, load_csv_dataset
from .features import build_feature_union, build_stemmed_tfidf
from .preprocessing import combine_title_and_text

AUTHENTIC_LABEL = 0
FAKE_LABEL = 1

VERDICT_AUTHENTIC = "this is authentic"
VERDICT_FAKE = "this is fake"
TUTORIAL_VERDICT_AUTHENTIC = "The News Is Real"
TUTORIAL_VERDICT_FAKE = "The News is Fake"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fake_news_model.joblib"


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a news article or headline."""

    verdict: str
    label: str
    confidence: float
    fake_probability: float
    authentic_probability: float
    top_signals: list[dict[str, Any]]

    @property
    def tutorial_verdict(self) -> str:
        return TUTORIAL_VERDICT_FAKE if self.label == "fake" else TUTORIAL_VERDICT_AUTHENTIC

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tutorial_verdict"] = self.tutorial_verdict
        return payload


@dataclass(frozen=True)
class TrainingReport:
    """Cross-validation and holdout evaluation summary."""

    best_model_name: str
    cv_results: dict[str, dict[str, float]]
    holdout_metrics: dict[str, Any]
    classification_summary: str
    dataset_size: int
    fake_count: int
    authentic_count: int


def _make_candidate_pipelines(
    random_state: int = 42,
    tutorial_only: bool = False,
) -> dict[str, Pipeline]:
    stemmed_logreg = Pipeline(
        [
            ("features", Pipeline([("stemmed_tfidf", build_stemmed_tfidf())])),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    if tutorial_only:
        return {"stemmed_tfidf_logreg": stemmed_logreg}

    lr = LogisticRegression(
        C=2.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    svc = CalibratedClassifierCV(
        estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=random_state),
        cv=3,
        method="sigmoid",
    )
    sgd = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=2000,
        tol=1e-4,
        class_weight="balanced",
        random_state=random_state,
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    ensemble = VotingClassifier(
        estimators=[
            (
                "lr",
                LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
            (
                "svc",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        C=1.0, class_weight="balanced", random_state=random_state
                    ),
                    cv=3,
                    method="sigmoid",
                ),
            ),
            (
                "sgd",
                SGDClassifier(
                    loss="log_loss",
                    alpha=1e-4,
                    max_iter=2000,
                    tol=1e-4,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ],
        voting="soft",
        weights=[2.0, 2.0, 1.0],
    )

    return {
        "stemmed_tfidf_logreg": stemmed_logreg,
        "logistic_regression": Pipeline(
            [("features", build_feature_union()), ("clf", lr)]
        ),
        "calibrated_linear_svc": Pipeline(
            [("features", build_feature_union()), ("clf", svc)]
        ),
        "sgd_log_loss": Pipeline(
            [("features", build_feature_union()), ("clf", sgd)]
        ),
        "random_forest": Pipeline(
            [("features", build_feature_union()), ("clf", rf)]
        ),
        "soft_voting_ensemble": Pipeline(
            [("features", build_feature_union()), ("clf", ensemble)]
        ),
    }


def _single_estimator_weights(est: Any) -> np.ndarray | None:
    if hasattr(est, "coef_"):
        return np.asarray(est.coef_[0], dtype=np.float64)
    if hasattr(est, "calibrated_classifiers_"):
        sub_weights = []
        for cal in est.calibrated_classifiers_:
            inner = getattr(cal, "estimator", None)
            if inner is not None and hasattr(inner, "coef_"):
                sub_weights.append(np.asarray(inner.coef_[0], dtype=np.float64))
        if sub_weights:
            return np.mean(sub_weights, axis=0)
    return None


def _extract_linear_weights(clf: Any) -> np.ndarray | None:
    """Return 1D linear weights toward FAKE_LABEL if available."""
    direct = _single_estimator_weights(clf)
    if direct is not None:
        return direct
    if hasattr(clf, "named_estimators_"):
        weights_list = []
        for est in clf.named_estimators_.values():
            w = _single_estimator_weights(est)
            if w is not None:
                weights_list.append(w)
        if weights_list:
            return np.mean(weights_list, axis=0)
    return None


def _readable_feature_name(raw_name: str) -> tuple[str, bool]:
    """Convert sklearn feature name into readable label and display flag."""
    if raw_name.startswith("word_tfidf__"):
        term = raw_name.split("__", 1)[1]
        return f"phrase '{term}'", True
    if raw_name.startswith("stemmed_tfidf__"):
        term = raw_name.split("__", 1)[1]
        return f"stem '{term}'", True
    if raw_name.startswith("stylometric__"):
        metric = raw_name.split("__", 1)[1].replace("_", " ")
        return f"style: {metric}", True
    if raw_name.startswith("char_tfidf__"):
        return raw_name, False
    return raw_name, True


class FakeNewsDetector:
    """End-to-end fake news classifier producing 'this is fake' / 'this is authentic'."""

    def __init__(
        self,
        pipeline: Pipeline,
        model_name: str = "soft_voting_ensemble",
        training_report: TrainingReport | None = None,
        explainer_weights: np.ndarray | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.model_name = model_name
        self.training_report = training_report
        self.explainer_weights = explainer_weights

    @classmethod
    def train(
        cls,
        samples: list[NewsSample] | None = None,
        dataset_path: Path | str = DEFAULT_DATASET_PATH,
        test_size: float = 0.2,
        cv_folds: int = 5,
        random_state: int = 42,
        tutorial_only: bool = False,
    ) -> tuple["FakeNewsDetector", TrainingReport]:
        """Train candidate models, benchmark via CV + holdout, and fit best model."""
        if samples is None:
            samples = load_csv_dataset(dataset_path)

        texts = [sample.combined_text for sample in samples]
        labels = np.asarray([sample.label for sample in samples], dtype=int)

        fake_count = int(np.sum(labels == FAKE_LABEL))
        authentic_count = int(np.sum(labels == AUTHENTIC_LABEL))
        if fake_count == 0 or authentic_count == 0:
            raise ValueError("Dataset must contain both fake and authentic articles.")

        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=test_size,
            stratify=labels,
            random_state=random_state,
        )

        effective_folds = max(2, min(cv_folds, int(np.min(np.bincount(y_train)))))
        cv = StratifiedKFold(
            n_splits=effective_folds, shuffle=True, random_state=random_state
        )

        candidates = _make_candidate_pipelines(
            random_state=random_state,
            tutorial_only=tutorial_only,
        )
        cv_results: dict[str, dict[str, float]] = {}
        best_name = ""
        best_score = -1.0

        for name, pipe in candidates.items():
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=("accuracy", "f1", "roc_auc"),
                n_jobs=1,
            )
            summary = {
                "cv_accuracy": float(np.mean(scores["test_accuracy"])),
                "cv_f1": float(np.mean(scores["test_f1"])),
                "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
            }
            cv_results[name] = summary
            composite = (summary["cv_f1"] + summary["cv_roc_auc"]) / 2.0
            if composite > best_score:
                best_score = composite
                best_name = name

        # Evaluate best candidate on unseen holdout split
        holdout_pipeline = _make_candidate_pipelines(
            random_state=random_state,
            tutorial_only=tutorial_only,
        )[best_name]
        holdout_pipeline.fit(X_train, y_train)
        y_pred = holdout_pipeline.predict(X_test)
        y_prob = holdout_pipeline.predict_proba(X_test)[:, FAKE_LABEL]

        holdout_metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "confusion_matrix": confusion_matrix(
                y_test, y_pred, labels=[AUTHENTIC_LABEL, FAKE_LABEL]
            ).tolist(),
        }
        class_summary = classification_report(
            y_test,
            y_pred,
            labels=[AUTHENTIC_LABEL, FAKE_LABEL],
            target_names=["authentic", "fake"],
            digits=4,
            zero_division=0,
        )

        # Fit final production pipeline on full dataset
        final_pipeline = _make_candidate_pipelines(
            random_state=random_state,
            tutorial_only=tutorial_only,
        )[best_name]
        final_pipeline.fit(texts, labels)

        explainer_weights = _extract_linear_weights(final_pipeline.named_steps["clf"])
        if explainer_weights is None:
            features_step = final_pipeline.named_steps.get("features")
            if features_step is not None:
                transformed_full = features_step.transform(texts)
                surrogate = LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                )
                surrogate.fit(transformed_full, labels)
                explainer_weights = np.asarray(surrogate.coef_[0], dtype=np.float64)

        report = TrainingReport(
            best_model_name=best_name,
            cv_results=cv_results,
            holdout_metrics=holdout_metrics,
            classification_summary=class_summary,
            dataset_size=len(samples),
            fake_count=fake_count,
            authentic_count=authentic_count,
        )
        detector = cls(
            pipeline=final_pipeline,
            model_name=best_name,
            training_report=report,
            explainer_weights=explainer_weights,
        )
        return detector, report

    def predict(
        self,
        text: str = "",
        title: str = "",
        author: str = "",
    ) -> PredictionResult:
        """Predict whether a single article/headline is fake or authentic."""
        combined = combine_title_and_text(title=title, text=text, author=author)
        if not combined:
            raise ValueError("Input news text cannot be empty.")

        probs = self.pipeline.predict_proba([combined])[0]
        auth_prob = float(probs[AUTHENTIC_LABEL])
        fake_prob = float(probs[FAKE_LABEL])

        is_fake = fake_prob >= 0.5
        verdict = VERDICT_FAKE if is_fake else VERDICT_AUTHENTIC
        label = "fake" if is_fake else "authentic"
        confidence = fake_prob if is_fake else auth_prob
        signals = self._explain_prediction(combined)

        return PredictionResult(
            verdict=verdict,
            label=label,
            confidence=round(confidence, 4),
            fake_probability=round(fake_prob, 4),
            authentic_probability=round(auth_prob, 4),
            top_signals=signals,
        )

    def predict_batch(
        self, items: list[str] | list[tuple[str, str]]
    ) -> list[PredictionResult]:
        """Predict verdicts for multiple articles or (title, text) pairs."""
        results: list[PredictionResult] = []
        for item in items:
            if isinstance(item, tuple):
                title, body = item
                results.append(self.predict(text=body, title=title))
            else:
                results.append(self.predict(text=item))
        return results

    def _explain_prediction(self, combined_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Extract top interpretable word/stylometric contributors."""
        features_step = self.pipeline.named_steps.get("features")
        clf_step = self.pipeline.named_steps.get("clf")
        if features_step is None or clf_step is None:
            return []

        weights = _extract_linear_weights(clf_step)
        if weights is None:
            weights = self.explainer_weights
        if weights is None:
            return []

        try:
            feature_names = features_step.get_feature_names_out()
            transformed = features_step.transform([combined_text])
        except Exception:
            return []

        row = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
        contributions = row * weights

        # Rank non-zero interpretable contributions by magnitude
        nonzero_indices = np.where(np.abs(row) > 1e-9)[0]
        ranked = sorted(
            nonzero_indices,
            key=lambda idx: abs(float(contributions[idx])),
            reverse=True,
        )

        signals: list[dict[str, Any]] = []
        for idx in ranked:
            readable, include = _readable_feature_name(str(feature_names[idx]))
            if not include:
                continue
            contrib = float(contributions[idx])
            if abs(contrib) < 1e-4:
                continue
            signals.append(
                {
                    "feature": readable,
                    "direction": "fake" if contrib > 0 else "authentic",
                    "impact": round(abs(contrib), 4),
                }
            )
            if len(signals) >= top_k:
                break
        return signals

    def save(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Persist trained detector to disk."""
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "model_name": self.model_name,
            "training_report": self.training_report,
            "explainer_weights": self.explainer_weights,
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, model_path: Path | str = DEFAULT_MODEL_PATH) -> "FakeNewsDetector":
        """Load a previously saved detector from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {path}. Run `python train.py` first."
            )
        payload = joblib.load(path)
        return cls(
            pipeline=payload["pipeline"],
            model_name=payload.get("model_name", "unknown"),
            training_report=payload.get("training_report"),
            explainer_weights=payload.get("explainer_weights"),
        )
