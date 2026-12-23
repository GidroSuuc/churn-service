from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict

app = FastAPI(title="Churn Prediction API", version="1.0.0")

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}

@app.post("/predict")
def predict_churn(customer: Customer):
    proba = predict(customer.model_dump())
    return {
        "churn_probability": proba,
        "will_churn": proba >= 0.5
    }