import pandas as pd
import joblib
import os
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from src.features import add_business_features
from src.pipeline import get_preprocessing_pipeline

def run_training():
    # 1. Load Data
    df = pd.read_csv("data/churn_frame.csv")
    
    # 2. Add Engineered Features[cite: 1]
    df = add_business_features(df)
    
    # 3. Separate Target[cite: 1]
    X = df.drop(columns=["churned_next_cycle", "customer_id"], errors="ignore")
    y = df["churned_next_cycle"]
    
    # 4. Define full Pipeline[cite: 1]
    clf = Pipeline(steps=[
        ("preprocessor", get_preprocessing_pipeline()),
        ("classifier", XGBClassifier(n_estimators=300, learning_rate=0.05))
    ])
    
    print("🚀 Training model...")
    clf.fit(X, y)
    
    # 5. Save the 'Brain' of the project[cite: 1]
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/churn_model.joblib")
    print("✅ Success! Model saved to models/churn_model.joblib")

if __name__ == "__main__":
    run_training()