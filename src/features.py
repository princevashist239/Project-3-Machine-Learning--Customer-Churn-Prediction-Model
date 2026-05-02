import pandas as pd

def add_business_features(df):
    """
    Transforms raw customer data into high-signal industry features.
    """
    df = df.copy()
    # Engagement: How active are they?
    df["engagement_rate"] = (df["active_days"] / 30.0).clip(0, 1)
    
    # Support Stress: High tickets + SLA breaches indicate frustration
    df["support_intensity"] = df["support_tickets"] + (3 * df.get("sla_breaches", 0))
    
    # Usage Efficiency: Relative usage vs cost
    df["usage_per_dollar"] = df["monthly_usage_hours"] / (df["billing_amount"] + 1)
    
    return df