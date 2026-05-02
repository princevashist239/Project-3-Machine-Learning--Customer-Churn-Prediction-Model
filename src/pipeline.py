from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Strictly numeric columns
NUMERIC_FEATURES = [
    "billing_amount", "tenure_months", "active_days", 
    "support_tickets", "monthly_usage_hours",
    "engagement_rate", "support_intensity", "usage_per_dollar"
]

# Categorical columns (Strings)
CATEGORICAL_FEATURES = ["plan_tier", "region"]

def get_preprocessing_pipeline():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])