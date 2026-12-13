"""Check whether the rows of data/bank.csv are in chronological order.

READ-ONLY. Writes nothing. Loads ONLY the 'month' predictor
(usecols), so no outcome labels are read and the temporal test
block is not examined in any outcome-related way.

If the file is in time order, 'month' should change in a few dozen
long runs (the campaign moves through the calendar). If the rows
were shuffled, month would change thousands of times.

Run this BEFORE 10_bank_temporal_development.py. If the file does
not look chronological, do not run the temporal experiment.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bank.csv"

if not DATA.exists():
    raise FileNotFoundError("Missing data/bank.csv.")

month = (
    pd.read_csv(DATA, usecols=["month"])["month"]
    .astype(str).str.strip().str.lower().to_numpy()
)
n = len(month)

# --------------------------------------------------
# 1. RUN-LENGTH ENCODING OF THE MONTH SEQUENCE
# --------------------------------------------------

change = np.flatnonzero(month[1:] != month[:-1]) + 1
starts = np.r_[0, change]
ends = np.r_[change, n]
runs = [(month[s], int(e - s)) for s, e in zip(starts, ends)]

print(f"Rows: {n:,}")
print(f"Number of month runs: {len(runs):,}")
print("First 40 runs (month, length):")
print(runs[:40])
print("Last 10 runs:")
print(runs[-10:])

if len(runs) > 200:
    print(
        "\nWARNING: very many month changes. The rows do NOT look "
        "chronological; do not run the temporal experiment."
    )
else:
    print(
        "\nFew month changes: the rows look ordered. Compare the "
        "run pattern with the UCI documentation before relying on it."
    )

# --------------------------------------------------
# 2. MONTH COMPOSITION OF THE THREE TEMPORAL BLOCKS
# --------------------------------------------------

# Same formula as temporal_indices() in the development script.
n_train = int(np.floor(0.60 * n))
n_cal = (n - n_train) // 2

blocks = {
    "train": month[:n_train],
    "calibration": month[n_train:n_train + n_cal],
    "test": month[n_train + n_cal:],
}

table = pd.DataFrame({
    name: pd.Series(values).value_counts(normalize=True)
    for name, values in blocks.items()
}).fillna(0.0).round(3)

print("\nShare of rows by month in each temporal block "
      "(predictor only; no outcomes):")
print(table.to_string())