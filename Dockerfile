FROM python:3.11-slim

WORKDIR /app

COPY models/ models/
COPY serving/ serving/
COPY src/pipeline.py src/pipeline.py
COPY requirements.txt .

RUN pip install --no-cache-dir fastapi uvicorn joblib pandas scikit-learn xgboost

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
