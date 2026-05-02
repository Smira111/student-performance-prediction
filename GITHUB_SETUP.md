# GitHub Setup Guide — Student Performance Prediction

## Step 1: Initialize git
```bash
cd Student-Performance-Prediction
git init
git add .
git commit -m "feat: initial Student Performance Prediction System"
```

## Step 2: Create GitHub repo
1. Go to https://github.com/new
2. Name: `Student-Performance-Prediction`
3. Description: `ML system to predict student pass/fail with XGBoost, Streamlit dashboard, and FastAPI`
4. Public ✅ | Add README ❌ (we already have one)

## Step 3: Push
```bash
git remote add origin https://github.com/YOUR_USERNAME/Student-Performance-Prediction.git
git branch -M main
git push -u origin main
```

## Step 4: Add GitHub Topics
Add these topics to your repo (Settings > About):
`machine-learning`, `python`, `streamlit`, `xgboost`, `education`, `fastapi`, `data-science`, `student-performance`

## Step 5: Day-by-Day Proof Strategy

| Day | Task |
|-----|------|
| Day 1 | Push initial code + README |
| Day 2 | Add EDA notebook with visualizations |
| Day 3 | Improve dashboard UI + screenshots |
| Day 4 | Add SHAP waterfall plots in notebooks |
| Day 5 | Add Docker deploy instructions |
| Day 6 | Write LinkedIn post with dashboard GIF |
| Day 7 | Polish README with metrics badges |

## Screenshots to Capture
1. Dashboard Overview page (grade distribution charts)
2. Predict Student page (filled form + risk gauge)
3. Batch Scoring results table
4. EDA correlation heatmap
5. Model Info page with metrics
6. FastAPI Swagger UI at `/docs`
