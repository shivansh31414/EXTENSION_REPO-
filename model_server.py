from pathlib import Path
from typing import Any
import string

import joblib
import nltk
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "review_model.joblib"

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


def convert_text(review: str) -> list[str]:
    without_punctuation = "".join(character for character in review if character not in string.punctuation)
    return [word for word in without_punctuation.split() if word.lower() not in STOP_WORDS]


def build_model() -> Pipeline:
    dataframe = pd.read_csv(DATASET_PATH)
    text_column = "text_"
    label_column = "label"
    dataframe = dataframe.dropna(subset=[text_column, label_column])
    features = dataframe[text_column].astype(str)
    labels = dataframe[label_column].astype(str)

    model = Pipeline([
        ("bow", CountVectorizer(analyzer=convert_text)),
        ("tfidf", TfidfTransformer()),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ])
    model.fit(features, labels)
    joblib.dump(model, MODEL_PATH)
    return model


def load_model() -> Pipeline:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_mtime >= DATASET_PATH.stat().st_mtime:
        return joblib.load(MODEL_PATH)
    return build_model()


model = load_model()
app = FastAPI(title="Fake Product Review Detector", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ReviewRequest(BaseModel):
    text: str = Field(min_length=3, max_length=10000)


def label_name(label: str) -> str:
    return {"OR": "Likely real", "CG": "Likely fake"}.get(label, label)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": "random-forest", "labels": ["CG", "OR"]}


@app.post("/predict")
def predict(request: ReviewRequest) -> dict[str, Any]:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Review text cannot be empty")

    prediction = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    confidence = float(probabilities[list(classes).index(prediction)])
    return {
        "label": prediction,
        "verdict": label_name(prediction),
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 1),
    }
