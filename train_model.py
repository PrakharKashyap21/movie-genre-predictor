"""
Train on data/sample_movies.csv and save the TF-IDF + LogisticRegression pipeline.

Run once before starting the Streamlit app:
    python train_model.py
"""

from __future__ import annotations

from pathlib import Path

from data_loader import load_movies
from movie_genre_predictor import MovieGenrePredictor, save_model


def main() -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "data" / "sample_movies.csv"
    out_dir = root / "models"
    out_path = out_dir / "genre_pipeline.joblib"
    out_dir.mkdir(parents=True, exist_ok=True)

    texts, labels = load_movies(csv_path)
    model = MovieGenrePredictor()
    model.fit(texts, labels)
    save_model(model, out_path)
    print(f"Saved pipeline to {out_path}")


if __name__ == "__main__":
    main()
