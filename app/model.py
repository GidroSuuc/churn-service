import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "model.pkl"
_model = None

def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model

def predict(data: dict) -> float:
    df = pd.DataFrame([data])
    model = get_model()
    proba = model.predict_proba(df)[0][1]
    return float(round(proba, 4))