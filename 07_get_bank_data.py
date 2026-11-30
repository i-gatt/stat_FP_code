"""Download UCI Bank Marketing and save the 15 pre-call predictors."""

from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

bank = fetch_ucirepo(id=222)

X = bank.data.features.copy()
y = bank.data.targets.iloc[:, 0].astype(str).str.strip().str.lower()
X.columns = X.columns.astype(str).str.strip()

# Verify that UCI supplied the intended dataset version.
if len(X) != 45211 or X.shape[1] != 16:
    raise ValueError(
        f"Unexpected UCI variant: {X.shape}; "
        "expected (45211, 16)."
    )

if "duration" not in X.columns:
    raise ValueError("Expected duration predictor was not found.")

if set(y.unique()) != {"yes", "no"}:
    raise ValueError(f"Unexpected target labels: {y.unique()}")

# Duration is unknown before a marketing call takes place.
X = X.drop(columns="duration")

# Preserve the UCI 'unknown' categories as categories.
bank_df = X.copy()
bank_df["subscribed"] = (y == "yes").astype(int)

output = DATA_DIR / "bank.csv"
bank_df.to_csv(output, index=False)

print(f"Saved: {output}")
print(f"Observations: {len(bank_df):,}")
print(f"Predictors: {X.shape[1]}")
print(f"Subscribed (1): {bank_df['subscribed'].sum():,}")
print(f"Did not subscribe (0): {(bank_df['subscribed'] == 0).sum():,}")
print(f"Positive class rate: {bank_df['subscribed'].mean():.4f}")
print(
    f"Rows with missing input values: "
    f"{X.isna().any(axis=1).sum():,}"
)
print("Predictors:", ", ".join(X.columns))