# NewsGuard — Fake News Detection & Credibility Scoring

Educational starter project matching the Code-A-Nova Task 5 brief.

## Included
- Text cleaning, tokenization, stopword removal and spaCy lemmatization (fallback if spaCy model is absent)
- FeatureUnion: TF-IDF unigram/bigram + Word2Vec sentence vectors + readability, sentiment, length and punctuation features
- Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest and optional XGBoost
- Stratified 5-fold CV, GridSearchCV, held-out test evaluation, joblib export
- SHAP TreeExplainer helper for supported tree models
- Flask POST /predict JSON API and Gradio UI
- MLflow logging hook, model card and pytest tests

> Responsible-use note: This is an educational research prototype, not a fact-checker. It cannot establish whether a story is true or a publisher is credible. Predictions may be wrong or biased by data, language, source, topic or time period. Do not use for censorship or consequential decisions. Verify claims independently.

## Setup
Python 3.11 recommended.
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Install a platform-compatible PyTorch is not needed for this project. XGBoost may be skipped automatically if unavailable.

## Dataset
Provide a CSV at `data/news.csv` with columns `text,label`. Labels must be `real`/`fake` or 1/0 (1=real, 0=fake). Use a properly licensed dataset. LIAR has multiple truth-rating categories; document a defensible mapping rather than silently treating all labels as binary truth. The brief requires at least 5,000 samples; this ZIP contains no dataset.

```bash
python prepare_data.py --input data/news.csv
```
Creates stratified 80/10/10 train/validation/test CSVs. Remove duplicates and check publisher/source leakage; split by source/time where feasible. Do not use test data for tuning.

## Train and compare
```bash
python train.py --data-dir data --cv 5
```
The feature pipeline is fitted within each CV fold. Five models are compared where XGBoost is available; the top candidate is tuned with GridSearchCV. Reports are written to `reports/`, model to `models/best_model.joblib`. MLflow logging is attempted when installed/configured.

## Evaluate
```bash
python evaluate.py --data-dir data --model models/best_model.joblib
```

## Explain a prediction
```bash
python explain.py --text "Paste article text here"
```
Tree SHAP is supported for Random Forest/XGBoost. SHAP feature attributions are not evidence of truth.

## Flask API
```bash
python api.py
```
Health: `GET http://127.0.0.1:5000/health`
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{"text":"Example article text"}'
```
Malformed JSON, missing or blank text returns HTTP 400. Response includes label, real-class model probability mapped to 0–100, and available top features. This score is not verified credibility.

## Gradio UI
```bash
python ui.py
```

## Tests
```bash
pytest -q
```

## 10-day plan mapping
1 dataset/EDA; 2 preprocessing; 3 TF-IDF; 4 Word2Vec and auxiliary features; 5 FeatureUnion and baselines; 6 advanced models/tuning; 7 evaluation/export; 8 SHAP; 9 Flask/Gradio; 10 model card, MLflow, tests and demo.

F1 > 0.88 is a target, not guaranteed. Report actual held-out metrics; never fabricate results.
