# Movie Genre Predictor

Streamlit app that predicts a movie genre from a short description using TF-IDF and logistic regression.

## Local run

```bash
pip install -r requirements.txt
python train_model.py   # writes models/genre_pipeline.joblib
streamlit run app.py
```

## Push to GitHub

Create a **new empty** repository on GitHub (no README), then:

```bash
cd "/path/to/movie genre predictor"
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Use SSH instead of HTTPS if you prefer.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (see above).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **Create app** → pick this repo, branch `main`, main file **`app.py`**.
4. Deploy. The bundled `models/genre_pipeline.joblib` is included so the app runs without training on startup.

Optional: set `MOVIE_GENRE_MODEL_PATH` in the app’s **Secrets** only if you host the model elsewhere.
