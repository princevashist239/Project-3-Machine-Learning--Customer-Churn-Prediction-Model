from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from src.features import add_business_features

# THIS BLOCK UPDATES THE TITLE AND DESCRIPTION IN YOUR SWAGGER UI
app = FastAPI(
    title="ChurnWatch: Customer Retention AI", 
    description="Industry-grade API for predicting customer churn probability.",
    version="1.0.0"
)

# Load your trained XGBoost model
model = joblib.load("models/churn_model.joblib")

# DEFINE THE DATA SCHEMA FOR CHURN
class CustomerProfile(BaseModel):
    billing_amount: float
    tenure_months: float
    active_days: float
    support_tickets: int
    sla_breaches: int
    monthly_usage_hours: float
    plan_tier: str
    region: str
    is_autopay: bool

# UPDATED URL PATH: Change from "/v1/score" to "/v1/predict-churn"
@app.post("/v1/predict-churn", summary="Predict Churn Risk")
def predict_risk(profile: CustomerProfile):
    # 1. Convert input to DataFrame
    input_df = pd.DataFrame([profile.model_dump()])
    
    # 2. Re-create the features the model was trained on
    processed_df = add_business_features(input_df)
    
    # 3. Generate prediction
    prob = model.predict_proba(processed_df)[0][1]
    
    return {
        "churn_probability": f"{prob*100:.2f}%",
        "risk_segment": "Critical" if prob > 0.8 else "Warning" if prob > 0.4 else "Stable",
        "suggested_action": "High-priority retention offer" if prob > 0.6 else "Standard follow-up"
    }