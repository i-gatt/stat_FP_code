"""Add 95% bootstrap CIs to the absolute test scores.

No model fitting, tuning, or calibration changes.
The script checks its results against the saved
final test scores before saving new tables.
"""

from pathlib import Path
from importlib import import_module
import hashlib

import joblib
import numpy as np
import pandas as pd

# Reuse the original final-test scoring functions.
final = import_module("04_final_test_once")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data" / "adult.csv"

N_BOOT = 2000
rng = np.random.default_rng(20261203)


# --------------------------------------------------
# 1. BOOTSTRAP CONFIDENCE INTERVAL
# --------------------------------------------------

def bootstrap_interval(row_losses):
    """95% percentile CI for an average test loss."""

    values = np.asarray(row_losses, dtype=float)
    n = len(values)

    means = np.empty(N_BOOT)

    for b in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        means[b] = values[draw].mean()

    low, high = np.percentile(means, [2.5, 97.5])

    return (
        float(values.mean()),
        float(low),
        float(high)
    )


# --------------------------------------------------
# 2. LOAD THE FROZEN MODELS AND ORIGINAL SCORES
# --------------------------------------------------

def main():

    if not (OUT / "FINAL_TEST_DONE.txt").exists():
        raise RuntimeError(
            "Run the locked final evaluation first."
        )

    bundle = joblib.load(
        OUT / "adult_fitted_models.joblib"
    )

    current_hash = hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest()

    if current_hash != bundle["dataset_sha256"]:
        raise RuntimeError(
            "The dataset has changed since model fitting."
        )

    old_results = pd.read_csv(
        OUT / "test_model_scores.csv"
    )

    old_constants = pd.read_csv(
        OUT / "test_constant_rules.csv"
    )

    df = pd.read_csv(DATA)

    y = df["income_gt_50k"].to_numpy(dtype=int)

    X = df.drop(
        columns=["income_gt_50k"]
    ).replace("?", np.nan)

    _, _, test_idx = final.split_indices(y)

    X_test = X.iloc[test_idx]
    y_test = y[test_idx]

    absolute_rows = []

    # --------------------------------------------------
    # 3. CALCULATE INTERVALS FOR ALL SIX CONFIGURATIONS
    # --------------------------------------------------

    for model_name, model in bundle["models"].items():

        raw = model.predict_proba(X_test)[:, 1]

        if model_name == "Logistic regression":
            platt_input = model.decision_function(X_test)
        else:
            platt_input = raw

        maps = bundle["calibrators"][model_name]

        probabilities = {
            "Raw": raw,

            "Platt": maps["Platt"].predict_proba(
                np.asarray(platt_input).reshape(-1, 1)
            )[:, 1],

            "Isotonic": maps["Isotonic"].predict(raw)
        }

        for method, p in probabilities.items():

            # NLL and the three classification costs
            scores = [
                (
                    "NLL",
                    "",
                    "nll",
                    final.nll_per_row(y_test, p)
                )
            ]

            for fp, fn in final.COST_PAIRS:

                scores.append((
                    "Cost",
                    f"{fp}:{fn}",
                    f"cost_{fp}_{fn}",
                    final.cost_per_row(
                        y_test, p, fp, fn
                    )
                ))

            # Original stored test results
            original = old_results.loc[
                (old_results["model"] == model_name)
                & (old_results["method"] == method)
            ]

            assert len(original) == 1

            for metric, ratio, column, per_row in scores:

                estimate, low, high = bootstrap_interval(
                    per_row
                )

                # Verify that the unchanged model produces
                # exactly the same test score as before.
                saved = original.iloc[0][column]

                if not np.isclose(
                    estimate, saved, rtol=0, atol=1e-9
                ):
                    raise RuntimeError(
                        f"Saved score mismatch: "
                        f"{model_name}, {method}, {column}"
                    )

                absolute_rows.append({
                    "model": model_name,
                    "method": method,
                    "metric": metric,
                    "cost_ratio": ratio,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high
                })

    # --------------------------------------------------
    # 4. CONSTANT-DECISION BENCHMARK INTERVALS
    # --------------------------------------------------

    constant_rows = []

    for fp, fn in final.COST_PAIRS:

        ratio = f"{fp}:{fn}"

        rules = {
            "Always below $50K": fn * (y_test == 1),
            "Always above $50K": fp * (y_test == 0)
        }

        original = old_constants.loc[
            old_constants["cost_ratio"] == ratio
        ]

        assert len(original) == 1

        for rule, per_row in rules.items():

            estimate, low, high = bootstrap_interval(
                per_row
            )

            if rule == "Always below $50K":
                column = "always_below_50k_cost"
            else:
                column = "always_above_50k_cost"

            saved = original.iloc[0][column]

            if not np.isclose(
                estimate, saved, rtol=0, atol=1e-9
            ):
                raise RuntimeError(
                    f"Saved benchmark mismatch: {ratio}, {rule}"
                )

            constant_rows.append({
                "rule": rule,
                "cost_ratio": ratio,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high
            })

    # --------------------------------------------------
    # 5. SAVE RESULTS
    # --------------------------------------------------

    absolute = pd.DataFrame(absolute_rows)
    constants = pd.DataFrame(constant_rows)

    absolute.to_csv(
        OUT / "test_absolute_intervals.csv",
        index=False
    )

    constants.to_csv(
        OUT / "test_constant_intervals.csv",
        index=False
    )

    print("\nABSOLUTE TEST SCORES WITH 95% BOOTSTRAP CIs")
    print(absolute.round(6).to_string(index=False))

    print("\nCONSTANT RULES WITH 95% BOOTSTRAP CIs")
    print(constants.round(6).to_string(index=False))

    print(
        "\nSaved two new CSV files. "
        "Original test scores verified and unchanged."
    )


if __name__ == "__main__":
    main()
