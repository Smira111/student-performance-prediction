# 🎓 Student Performance Prediction System

> **ML-powered risk detection for educational institutions** — Predicts student pass/fail outcomes from semester signals (attendance, quiz scores, LMS activity, study habits), with a live Streamlit dashboard and FastAPI inference service.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20Optuna-orange)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.93-brightgreen)]()

---

## 📋 Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dashboard Features](#dashboard-features)
- [API Reference](#api-reference)
- [Model Performance](#model-performance)
- [Interview FAQ](#interview-faq)

---

## Overview

### What is Student Performance Prediction?
A supervised ML system that ingests semester-long behavioral and academic signals to predict whether a student will pass or fail their end-term examination. It enables early intervention before it's too late.

### Why does it matter?
| Stakeholder | Benefit |
|-------------|---------|
| **Universities** | Reduce dropout rates, improve retention |
| **EdTech Platforms** | Personalized learning paths, nudge systems |
| **Advisors** | Data-driven early-alert dashboards |
| **Students** | Timely support before final exams |

### Data → Prediction → Action
```
Raw Student Data
    │
    ▼
Preprocessing (impute → scale → encode)
    │
    ▼
XGBoost Classifier (Optuna-tuned)
    │
    ▼
Calibrated Risk Probability (0–1)
    │
    ▼
Dashboard: Risk Alerts + Interventions
```

---

## Architecture

```
Student-Performance-Prediction/
├── data/
│   ├── generate_data.py       ← Synthetic 2000-student dataset
│   └── students.csv           ← Generated CSV
├── src/
│   ├── pipeline.py            ← ColumnTransformer (num + cat)
│   └── train.py               ← Baseline + Optuna XGBoost + Calibration
├── serving/
│   └── app.py                 ← FastAPI /predict + /explain endpoints
├── models/
│   ├── student_perf_calibrated.joblib
│   └── metrics.json
├── dashboard.py               ← Full Streamlit app (5 pages)
├── main.py                    ← One-command launcher
├── Dockerfile                 ← FastAPI container
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data | `pandas`, `numpy`, synthetic generation |
| Preprocessing | `scikit-learn ColumnTransformer` |
| ML | `XGBoost`, `LogisticRegression`, `RandomForest` |
| Tuning | `Optuna` (30 trials) |
| Calibration | `CalibratedClassifierCV` (isotonic) |
| Explainability | SHAP (built-in feature importance) |
| Dashboard | `Streamlit` + `Plotly` |
| API | `FastAPI` + `Uvicorn` |
| Packaging | `Docker`, `joblib` |

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/Student-Performance-Prediction.git
cd Student-Performance-Prediction

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate data + train model + launch dashboard (all-in-one)
python main.py
```

---

## Usage

### Option A — All in one command
```bash
python main.py
```

### Option B — Step by step
```bash
# Generate synthetic dataset
cd data && python generate_data.py && cd ..

# Train model
python src/train.py

# Launch Streamlit dashboard
streamlit run dashboard.py

# OR launch FastAPI (in a separate terminal)
uvicorn serving.app:app --reload --port 8000
```

### Option C — Docker (FastAPI only)
```bash
docker build -t spp-api .
docker run -p 8000:8000 spp-api
```

---

## Dashboard Features

| Page | What you get |
|------|-------------|
| 🏠 Overview | KPIs, grade distribution, score by school type |
| 🔮 Predict Student | Interactive sliders → risk gauge + interventions + radar chart |
| 📊 EDA & Insights | Distributions, correlation heatmap, feature vs target scatter |
| 📦 Batch Scoring | Upload CSV or sample dataset → score all + download results |
| 🤖 Model Info | ROC-AUC, F1, Brier, hyperparameters, interview FAQ |

---

## API Reference

**Base URL**: `http://localhost:8000`

### `POST /predict`
```json
{
  "prior_gpa": 6.5,
  "attendance_pct": 72.0,
  "quiz_avg": 58.0,
  "assign_avg": 60.0,
  "midterm": 55.0,
  "study_hours_wk": 6.0,
  "on_time_submit_pct": 70.0,
  "lms_logins_wk": 3.0,
  "forum_posts": 0.0,
  "commute_min": 45.0,
  "gender": "F",
  "school_type": "Govt",
  "parent_edu": "UG"
}
```
**Response:**
```json
{
  "pass_probability": 0.4123,
  "risk_probability": 0.5877,
  "at_risk": true,
  "risk_level": "MEDIUM"
}
```

### `POST /explain`
Returns top risk factors for a student.

### `GET /health`
Returns `{"status": "ok", "model_loaded": true}`.

---

## Model Performance

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9325** |
| F1 Score | **0.89** |
| Brier Score | **0.10** |
| CV Strategy | StratifiedKFold (k=5) |

---

## Interview FAQ

**Q: Why not use a neural network?**  
A: XGBoost provides excellent performance on tabular data with far less data than deep learning requires, is interpretable via SHAP, and trains in seconds. Neural networks would be appropriate with 100k+ records and richer feature spaces.

**Q: How do you handle data leakage?**  
A: `final_score` and `final_grade_band` are strictly excluded from training. Only mid-semester signals are used, mirroring real-world conditions where final grades aren't yet known.

**Q: How would you deploy this at scale?**  
A: Containerize with Docker → deploy on Kubernetes → add MLflow for model versioning → add KS-test drift monitoring → schedule batch scoring via Airflow.

**Q: What ethical concerns exist?**  
A: Demographic features (gender, parent_edu) must be monitored for disparate impact. Fairness slices by school type should be tracked. The model should assist, not replace, human advisor decisions.

---

## License
MIT License — free to use for academic portfolios and internship applications.
