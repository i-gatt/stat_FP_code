from pathlib import Path
import pandas as pd

# Import the plotting function from your existing script
from importlib import import_module

development = import_module("03_development")

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Load the existing paired bootstrap results
changes = pd.read_csv(
    RESULTS / "development_paired_changes.csv"
)

# Recreate the figures without refitting any models
development.plot_deltas(
    changes,
    "NLL",
    RESULTS / "development_nll_changes.png"
)

development.plot_deltas(
    changes,
    "Cost",
    RESULTS / "development_cost_changes.png"
)

print("Updated both figures successfully!")