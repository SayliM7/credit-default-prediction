# scripts/convert_to_csv.py
import pandas as pd
from pathlib import Path

in_path = Path("data/raw/german_credit.data")
out_path = Path("data/raw/german_credit.csv")

# Column names per UCI Statlog German dataset (21 columns; last is the label)
cols = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_commitment", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class"
]

if not in_path.exists():
    raise FileNotFoundError(f"Expected {in_path} but it doesn't exist. Check your path.")

# UCI file is whitespace-delimited, no header
df = pd.read_csv(in_path, delim_whitespace=True, header=None, names=cols)

# Save to CSV for the pipeline
df.to_csv(out_path, index=False)

print("✅ Saved CSV:", out_path)
print("Columns:", list(df.columns))
print("Unique class values:", df['class'].unique())
