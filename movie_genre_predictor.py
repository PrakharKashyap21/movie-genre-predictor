"""
Movie genre prediction: TF-IDF + Logistic Regression (multi-class).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import preprocess_text


@dataclass
class EvaluationResult:
    """Holds metrics after evaluating on a held-out set."""

    accuracy: float
    report: str


class MovieGenrePredictor:
    """
    Train and run a TF-IDF + Logistic Regression genre classifier.

    Expects one genre label per training example (multi-class classification).
    """

    def __init__(
        self,
        max_features: int = 20_000,
        ngram_range: tuple[int, int] = (1, 2),
        logistic_c: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state
        self._pipeline: Pipeline | None = None
        self._max_features = max_features
        self._ngram_range = ngram_range
        self._logistic_c = logistic_c

    def _build_pipeline(self) -> Pipeline:
        # Preprocessor runs on raw docs before tokenization; stopwords in English
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=preprocess_text,
                        stop_words="english",
                        max_features=self._max_features,
                        ngram_range=self._ngram_range,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        C=self._logistic_c,
                        solver="lbfgs",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> MovieGenrePredictor:
        """Fit the pipeline on training texts and genre labels."""
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(texts, labels)
        return self

    def predict(self, texts: str | list[str]) -> np.ndarray:
        """
        Predict genre(s) for one string or a list of strings.

        Returns an array of predicted label strings.
        """
        if self._pipeline is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if isinstance(texts, str):
            texts = [texts]
        return self._pipeline.predict(texts)

    def predict_proba(self, texts: str | list[str]) -> tuple[np.ndarray, np.ndarray]:
        """
        Return predicted probabilities and class names for each input.

        For a single string, returns (proba_1d, classes).
        """
        if self._pipeline is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if isinstance(texts, str):
            texts = [texts]
        clf = self._pipeline.named_steps["clf"]
        proba = self._pipeline.predict_proba(texts)
        classes = clf.classes_
        return proba, classes

    def evaluate(self, texts: list[str], labels: list[str]) -> EvaluationResult:
        """Compute accuracy and a full classification report."""
        if self._pipeline is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        y_pred = self._pipeline.predict(texts)
        acc = accuracy_score(labels, y_pred)
        report = classification_report(labels, y_pred, zero_division=0)
        return EvaluationResult(accuracy=acc, report=report)


def train_test_split_data(
    texts: list[str],
    labels: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Stratified split so each genre appears in train and test when possible."""
    return train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )


def train_and_evaluate(
    texts: list[str],
    labels: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[MovieGenrePredictor, EvaluationResult]:
    """
    Split data, fit MovieGenrePredictor, and evaluate on the test set.
    """
    X_train, X_test, y_train, y_test = train_test_split_data(
        texts, labels, test_size=test_size, random_state=random_state
    )
    model = MovieGenrePredictor(random_state=random_state)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    return model, metrics


def predict_genre(model: MovieGenrePredictor, plot_text: str) -> str:
    """
    Convenience: predict a single genre string for one plot description.
    """
    return str(model.predict(plot_text)[0])


def save_model(model: MovieGenrePredictor, path: str | Path) -> None:
    """Persist fitted pipeline with joblib."""
    import joblib

    if model._pipeline is None:
        raise RuntimeError("Nothing to save: model is not fitted.")
    joblib.dump(model._pipeline, path)


def load_model(path: str | Path) -> MovieGenrePredictor:
    """Load a pipeline saved with save_model."""
    import joblib

    m = MovieGenrePredictor()
    m._pipeline = joblib.load(path)
    return m
