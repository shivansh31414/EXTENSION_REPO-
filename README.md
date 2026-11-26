# Fake Product Review Detection

A local-first machine learning system and Chrome/Edge Manifest V3 browser extension that detects whether a product review is **Likely real (`OR`)** or **Likely fake (`CG`)**. All inference runs locally on your machine via a FastAPI server—review text never leaves your computer.

[![Watch the Demo](https://cdn.loom.com/sessions/thumbnails/066bbf65c58143abb6266ef827e396c3-with-play.gif)](https://www.loom.com/share/066bbf65c58143abb6266ef827e396c3)

> 📹 **Walkthrough Video:** [Watch the demo on Loom](https://www.loom.com/share/066bbf65c58143abb6266ef827e396c3)

---

## Table of Contents

- [Video Walkthrough](#video-walkthrough)
- [Project Structure](#project-structure)
- [Architecture Overview & UML Diagrams](#architecture-overview--uml-diagrams)
  - [Component Architecture](#component-architecture)
  - [Prediction Sequence Diagram](#prediction-sequence-diagram)
- [Machine Learning Algorithm Overview](#machine-learning-algorithm-overview)
  - [Dataset](#dataset)
  - [Text Preprocessing](#text-preprocessing)
  - [Feature Extraction & Classification Pipeline](#feature-extraction--classification-pipeline)
  - [Model Caching](#model-caching)
- [Getting Started](#getting-started)
  - [1. Run the Local Model Server](#1-run-the-local-model-server)
  - [2. Install the Browser Extension](#2-install-the-browser-extension)
- [API Reference](#api-reference)

---

## Video Walkthrough

Check out the full walkthrough showing how the browser extension interacts with the local FastAPI model server:

[![Watch the Demo Walkthrough](https://cdn.loom.com/sessions/thumbnails/066bbf65c58143abb6266ef827e396c3-with-play.gif)](https://www.loom.com/share/066bbf65c58143abb6266ef827e396c3)

👉 **[Watch the video on Loom](https://www.loom.com/share/066bbf65c58143abb6266ef827e396c3)**

---

## Project Structure

```text
fake-product-review-detection/
├── dataset.csv                        # Labeled review dataset (40,432 reviews: CG vs OR)
├── fake_product_review_detection.ipynb# Exploratory notebook & model prototyping
├── model_server.py                    # FastAPI server + scikit-learn training/inference pipeline
├── requirements.txt                   # Python dependencies
├── review_model.joblib                # Cached trained pipeline (auto-generated on first run)
└── extension/                         # Chrome / Edge Manifest V3 extension
    ├── manifest.json                  # Extension manifest (permissions, content script, popup)
    ├── content.js                     # Extracts review text from active web pages
    ├── popup.html                     # Extension popup UI
    ├── popup.css                      # Popup styling
    └── popup.js                       # Handles user input & calls local FastAPI server
```

---

## Architecture Overview & UML Diagrams

The system follows a **client-server local architecture** composed of two main layers:
1. **Browser Extension (Client):** A Manifest V3 extension (`extension/`) that either extracts review text from the active tab via `content.js` or accepts pasted text in `popup.html`.
2. **Local Inference Service (Server):** A FastAPI application (`model_server.py`) running on `http://127.0.0.1:8765` that loads (or trains and caches) the scikit-learn pipeline and returns predictions with confidence scores.

### Component Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (Chrome / Edge)"]
        Page["Product Web Page"]
        Content["content.js (Content Script)"]
        Popup["popup.html / popup.js (Extension UI)"]
        Page -->|"DOM Review Extraction"| Content
        Content -->|"Selected / Page Review"| Popup
    end

    subgraph LocalServer["Local Python Server (127.0.0.1:8765)"]
        API["FastAPI (model_server.py)"]
        Pipeline["scikit-learn Pipeline"]
        Cache["review_model.joblib"]
        Data["dataset.csv"]

        API -->|"predict() / predict_proba()"| Pipeline
        Cache -->|"Load if newer than dataset"| API
        Data -->|"Train if cache missing/stale"| Pipeline
        Pipeline -->|"Save model"| Cache
    end

    Popup -->|"POST /predict (JSON)"| API
    API -->|"Verdict + Confidence (JSON)"| Popup
```

### Prediction Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant Popup as Extension Popup (popup.js)
    participant Content as Content Script (content.js)
    participant API as FastAPI Server (model_server.py)
    participant Model as scikit-learn Pipeline

    User->>Popup: Clicks extension icon
    opt Extract from page
        User->>Popup: Clicks "Use page review"
        Popup->>Content: Request review text from active tab
        Content-->>Popup: Return extracted review text
    end
    User->>Popup: Clicks "Check review"
    Popup->>API: POST /predict { "text": "..." }
    API->>Model: model.predict([text]) & model.predict_proba([text])
    Model-->>API: Predicted label ("OR" or "CG") & class probabilities
    API-->>Popup: 200 OK { label, verdict, confidence, confidence_percent }
    Popup-->>User: Display "Likely real" or "Likely fake" + confidence %
```

---

## Machine Learning Algorithm Overview

The project uses a **supervised text classification pipeline** built with `scikit-learn` and `NLTK`.

### Dataset
- **Source:** `dataset.csv` containing **40,432** labeled product reviews (`text_` and `label` columns).
- **Classes (Balanced):**
  - `OR` (**Original / Likely real**): 20,216 samples
  - `CG` (**Computer-Generated / Likely fake**): 20,216 samples

### Text Preprocessing
Before vectorization, each review is tokenized by `convert_text(review)` in `model_server.py`:
1. **Punctuation Removal:** Strips all characters in `string.punctuation`.
2. **Tokenization:** Splits the cleaned string on whitespace into individual words.
3. **Stop-word Filtering:** Removes common English stop words using `nltk.corpus.stopwords` (case-insensitive).

### Feature Extraction & Classification Pipeline
The `scikit-learn` `Pipeline` chains three stages:

1. **Bag-of-Words (`CountVectorizer`):**
   - Uses `convert_text` as its custom `analyzer` to convert raw review text into a sparse matrix of token counts.
2. **TF-IDF Weighting (`TfidfTransformer`):**
   - Transforms raw token counts into **Term Frequency–Inverse Document Frequency (TF-IDF)** weights, down-weighting frequent terms that appear across many reviews and highlighting distinctive words.
3. **Random Forest (`RandomForestClassifier`):**
   - **Hyperparameters:** `n_estimators=200`, `random_state=42`, `n_jobs=-1` (parallelized across all CPU cores).
   - **How it works:** Trains an ensemble of 200 decision trees on bootstrapped subsets of the training data and random feature subsets. At inference time, each tree votes on whether the review is `OR` or `CG`, and `predict_proba()` computes the confidence score from the proportion of trees voting for the winning class.

### Model Caching
On startup, `load_model()` checks if `review_model.joblib` exists and has a modification timestamp newer than or equal to `dataset.csv`. If so, it loads the cached pipeline immediately; otherwise, `build_model()` retrains the pipeline on `dataset.csv` and saves the updated `review_model.joblib`.

---

## Getting Started

### 1. Run the Local Model Server

From the project root directory:

```powershell
py -m pip install -r requirements.txt
py -m uvicorn model_server:app --host 127.0.0.1 --port 8765
```

> **Note:** The first startup trains the Random Forest model and caches `review_model.joblib`. Subsequent startups load the cached model directly unless `dataset.csv` is modified.

### 2. Install the Browser Extension

1. Open `chrome://extensions` (Chrome) or `edge://extensions` (Edge).
2. Enable **Developer mode**.
3. Click **Load unpacked** and select the `extension` folder:
   ```text
   E:\Downloads\fake-product-review-detection\extension
   ```
   *(Select the `extension` folder that directly contains `manifest.json`, not the project root.)*
4. Open any product page, click the **Review Truth Check** extension icon, choose **Use page review** (or paste review text), and click **Check review**.

---

## API Reference

### `GET /health`
Returns server and model status.

**Response:**
```json
{
  "status": "ok",
  "model": "random-forest",
  "labels": ["CG", "OR"]
}
```

### `POST /predict`
Classifies a product review as likely real or likely fake.

**Request Body:**
```json
{
  "text": "This product works exactly as described and feels very sturdy."
}
```
*(Requires `text` length between 3 and 10,000 characters.)*

**Response:**
```json
{
  "label": "OR",
  "verdict": "Likely real",
  "confidence": 0.845,
  "confidence_percent": 84.5
}
```
