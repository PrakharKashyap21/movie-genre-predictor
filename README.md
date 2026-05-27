# Movie Genre Predictor

A **Streamlit web app** that predicts a movie's genre from a short text description using a classic NLP pipeline — TF-IDF vectorization paired with Multinomial Logistic Regression.

## ✨ Features

- **Instant genre prediction** — paste any movie description and get a result in milliseconds
- **10 supported genres** — Action, Comedy, Drama, Horror, Romance, Sci-Fi, Thriller, Animation, Documentary, Musical
- **Confidence score** — see how certain the model is about its top pick
- **Top-5 ranking** — proportional bar chart of the most likely genres
- **Signal word inspector** — expandable panel showing the TF-IDF tokens that drove the prediction
- **Cinematic dark UI** — custom CSS with per-genre color themes

## 🖥️ Demo

Input description - Predicted genre

*"A lone astronaut stranded on Mars must survive using science and wit…"* - 🚀 Sci-Fi |
*"Two mismatched roommates must plan a perfect wedding in 48 hours…"* - 😂 Comedy |
*"A family moves into a remote house and experiences terrifying events…"* - 👻 Horror | 

## Local run

```bash
pip install -r requirements.txt
python train_model.py   # writes models/genre_pipeline.joblib
streamlit run app.py

