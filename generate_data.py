import pandas as pd
import numpy as np
import os

# Create the data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

def generate_churn_data(n=1000):
    """Generates synthetic customer data for the churn model."""
    np.random.seed(42)
    data = {
        'customer_id': range(1, n + 1),
        'billing_amount': np.random.uniform(20, 200, n),
        'tenure_months': np.random.randint(1, 72, n),
        'active_days': np.random.randint(0, 31, n),
        'support_tickets': np.random.randint(0, 10, n),
        'sla_breaches': np.random.randint(0, 3, n),
        'monthly_usage_hours': np.random.uniform(10, 500, n),
        'plan_tier': np.random.choice(['Basic', 'Standard', 'Premium'], n),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n),
        'is_autopay': np.random.choice([True, False], n),
        'churned_next_cycle': np.random.choice([0, 1], n, p=[0.8, 0.2])
    }
    df = pd.DataFrame(data)
    # Save specifically as CSV as expected by your main.py
    df.to_csv('data/churn_frame.csv', index=False)
    print("✅ Successfully generated data/churn_frame.csv")

if __name__ == "__main__":
    generate_churn_data()