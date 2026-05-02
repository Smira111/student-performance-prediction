"""
FastAPI Inference Service
Endpoints: POST /predict, POST /explain, GET /health
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import os

app = FastAPI(
    title="Student Performance Prediction API",
    description="ML-powered student risk scoring with XGBoost + Calibration",
    version="1.0.0"
)

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, "models", "student_perf_calibrated.joblib")

try:
    model = joblib.load(MODEL_PATH)
except Exception:
    model = None

FEATURE_COLS = [
    "prior_gpa", "attendance_pct", "quiz_avg", "assign_avg",
    "midterm", "study_hours_wk", "on_time_submit_pct",
    "lms_logins_wk", "forum_posts", "commute_min",
    "gender", "school_type", "parent_edu"
]

class StudentFeatures(BaseModel):
    prior_gpa: float = Field(..., ge=0, le=10, example=6.5)
    attendance_pct: float = Field(..., ge=0, le=100, example=72.0)
    quiz_avg: float = Field(..., ge=0, le=100, example=58.0)
    assign_avg: float = Field(..., ge=0, le=100, example=60.0)
    midterm: float = Field(..., ge=0, le=100, example=55.0)
    study_hours_wk: float = Field(..., ge=0, le=50, example=6.0)
    on_time_submit_pct: float = Field(..., ge=0, le=100, example=70.0)
    lms_logins_wk: float = Field(..., ge=0, le=50, example=3.0)
    forum_posts: float = Field(..., ge=0, example=0.0)
    commute_min: float = Field(..., ge=0, le=300, example=45.0)
    gender: str = Field(..., example="F")
    school_type: str = Field(..., example="Govt")
    parent_edu: str = Field(..., example="UG")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(x: StudentFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run src/train.py first.")
    row = pd.DataFrame([x.model_dump()])[FEATURE_COLS]
    proba_pass = float(model.predict_proba(row)[0, 1])
    risk_prob  = 1.0 - proba_pass
    at_risk    = risk_prob >= 0.5
    risk_level = "HIGH" if risk_prob >= 0.7 else "MEDIUM" if risk_prob >= 0.4 else "LOW"
    return {
        "pass_probability": round(proba_pass, 4),
        "risk_probability": round(risk_prob, 4),
        "at_risk":          at_risk,
        "risk_level":       risk_level
    }

@app.post("/explain")
def explain(x: StudentFeatures):
    """Returns rule-based top risk factors."""
    data = x.model_dump()
    factors = []
    if data["attendance_pct"] < 65:   factors.append("low_attendance")
    if data["quiz_avg"] < 50:          factors.append("weak_quizzes")
    if data["lms_logins_wk"] < 3:     factors.append("low_lms_activity")
    if data["study_hours_wk"] < 5:    factors.append("insufficient_study_hours")
    if data["on_time_submit_pct"] < 60: factors.append("late_submissions")
    if not factors:
        factors = ["performing_well"]
    return {"top_risk_factors": factors}
