"""
Train and evaluate a movie genre predictor on a CSV, then run example predictions.

Run from the project folder:
    python main.py
"""

from __future__ import annotations

from pathlib import Path

from data_loader import load_movies
from movie_genre_predictor import (
    MovieGenrePredictor,
    predict_genre,
    train_and_evaluate,
)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / "data" / "sample_movies.csv"

    print("Loading data...")
    texts, labels = load_movies(csv_path, text_column="plot", label_column="genre")
    print(f"Loaded {len(texts)} examples.")

    print("\nTraining with TF-IDF + Logistic Regression...")
    model, result = train_and_evaluate(texts, labels, test_size=0.25, random_state=42)

    print(f"\nTest accuracy: {result.accuracy:.4f}")
    print("\nClassification report (test set):\n")
    print(result.report)

    examples = [
        "A haunted hotel drives a caretaker to violence as winter isolates his family.",
        "A goofy talk-show host accidentally becomes president and hires his friends.",
    ]
    print("\n--- Example predictions ---")
    for ex in examples:
        pred = predict_genre(model, ex)
        proba, classes = model.predict_proba(ex)
        top = sorted(zip(classes, proba[0]), key=lambda x: -x[1])[:3]
        top_str = ", ".join(f"{g}: {p:.3f}" for g, p in top)
        print(f"\nPlot: {ex}\n  Predicted genre: {pred}\n  Top scores: {top_str}")


if __name__ == "__main__":
    main()
