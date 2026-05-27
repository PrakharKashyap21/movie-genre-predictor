"""
Streamlit UI for movie genre prediction (TF-IDF + Logistic Regression pipeline).

Run:
    streamlit run app.py

Train and save the model first:
    python train_model.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from movie_genre_predictor import load_model
from preprocessing import preprocess_text

DEFAULT_MODEL_REL = Path("models") / "genre_pipeline.joblib"


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _model_path() -> Path:
    env = os.environ.get("MOVIE_GENRE_MODEL_PATH")
    if env:
        return Path(env).expanduser().resolve()
    return (_project_root() / DEFAULT_MODEL_REL).resolve()


@st.cache_resource(show_spinner=False)
def _load_predictor(path_str: str):
    """Load joblib pipeline once; path string keeps cache key stable."""
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return load_model(path)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 900px; }
            h1 { font-weight: 700; letter-spacing: -0.02em; }
            .genre-card {
                background: linear-gradient(135deg, rgba(99, 102, 241, 0.12) 0%, rgba(168, 85, 247, 0.08) 100%);
                border: 1px solid rgba(99, 102, 241, 0.25);
                border-radius: 16px;
                padding: 1.25rem 1.5rem;
                margin: 1rem 0 1.5rem 0;
            }
            .genre-label { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6366f1; margin-bottom: 0.35rem; }
            .genre-value { font-size: 1.75rem; font-weight: 700; color: #1e1b4b; }
            div[data-testid="stExpander"] details { border-radius: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Movie Genre Predictor",
        page_icon="🎬",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    model_file = _model_path()

    with st.sidebar:
        st.markdown("### About")
        st.caption(
            "Enter a short movie description. The app uses a TF-IDF vectorizer "
            "and logistic regression trained on bundled sample data."
        )
        st.markdown("---")
        st.markdown("**Model file**")
        st.code(str(model_file), language=None)
        if not model_file.is_file():
            st.error("Model not found. Run `python train_model.py` from the project folder.")
        else:
            st.success("Model file found — it loads when you click Predict.")
        st.markdown("---")
        st.caption("Tip: set `MOVIE_GENRE_MODEL_PATH` to use a custom `.joblib` file.")

    st.title("Movie Genre Predictor")
    st.caption("Paste a plot or synopsis below — we’ll guess the genre.")

    desc_key = "movie_description_input"

    description = st.text_area(
        "Movie description",
        height=180,
        placeholder="Example: A haunted hotel isolates a caretaker and his family through a long winter, pushing him toward violence…",
        label_visibility="collapsed",
        key=desc_key,
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        predict_clicked = st.button("Predict genre", type="primary", use_container_width=True)
    with col2:
        clear_clicked = st.button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state[desc_key] = ""
        st.rerun()

    if predict_clicked:
        text = (description or "").strip()
        if not text:
            st.warning("Please enter a movie description before predicting.")
            return

        if not model_file.is_file():
            st.error(
                f"**Model file missing** at `{model_file}`.\n\n"
                "Train and save the pipeline by running:\n\n"
                "`python train_model.py`"
            )
            return

        try:
            model = _load_predictor(str(model_file))
        except FileNotFoundError as e:
            st.error(str(e))
            return
        except Exception as e:
            st.error("Could not load the saved model. The file may be corrupt or incompatible.")
            with st.expander("Technical details"):
                st.exception(e)
            return

        try:
            preprocessed = preprocess_text(text)
            top_genre = str(model.predict(text)[0])
            proba, classes = model.predict_proba(text)
            scores = proba[0]
            order = sorted(zip(classes, scores), key=lambda x: -x[1])
        except Exception as e:
            st.error("Prediction failed. Check that the input is valid text.")
            with st.expander("Technical details"):
                st.exception(e)
            return

        st.markdown(
            f"""
            <div class="genre-card">
                <div class="genre-label">Predicted genre</div>
                <div class="genre-value">{top_genre}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df = pd.DataFrame(
            {"Genre": [g for g, _ in order], "Probability": [float(s) for _, s in order]}
        )
        st.markdown("**Probability by genre**")
        chart_h = min(380, max(200, 32 * len(df)))
        st.bar_chart(
            df,
            x="Probability",
            y="Genre",
            horizontal=True,
            height=chart_h,
        )

        with st.expander("Preprocessed text (for debugging)", expanded=False):
            st.text(preprocessed if preprocessed else "(empty after cleaning)")


if __name__ == "__main__":
    main()
