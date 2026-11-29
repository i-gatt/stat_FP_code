"""Final one-time Adult test evaluation.

Run only AFTER reviewing the development results.
Do not change models or calibration choices after
viewing the final test results.
"""

from pathlib import Path
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "adult.csv"
OUT = ROOT / "results"

SEED = 42
EPS = 1e-6

COST_PAIRS = [(1, 1), (1, 5), (5, 1)]
BOOTSTRAP_SAMPLES = 2000


# --------------------------------------------------
# 2. RECREATE ORIGINAL SPLIT
# --------------------------------------------------

def split_indices(y):

    all_idx = np.arange(len(y))

    train_idx, remainder_idx = train_test_split(
        all_idx,
        train_size=0.60,
        stratify=y,
        random_state=SEED
    )

    cal_idx, test_idx = train_test_split(
        remainder_idx,
        test_size=0.50,
        stratify=y[remainder_idx],
        random_state=SEED
    )

    return train_idx, cal_idx, test_idx


# --------------------------------------------------
# 3. EVALUATION METRICS
# --------------------------------------------------

def nll_per_row(y, p):

    p = np.clip(
        np.asarray(p),
        EPS,
        1 - EPS
    )

    y = np.asarray(y)

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def cost_per_row(y, p, fp, fn):

    y = np.asarray(y)

    threshold = fp / (fp + fn)

    predicted = np.asarray(p) >= threshold

    return (
        fp * (predicted & (y == 0))
        + fn * ((~predicted) & (y == 1))
    )


# --------------------------------------------------
# 4. PAIRED BOOTSTRAP
# --------------------------------------------------

def paired_ci(difference, rng):

    difference = np.asarray(difference)
    n = len(difference)

    estimates = np.empty(BOOTSTRAP_SAMPLES)

    for b in range(BOOTSTRAP_SAMPLES):

        samples = rng.integers(
            0, n, size=n
        )

        estimates[b] = difference[samples].mean()

    low, high = np.percentile(
        estimates, [2.5, 97.5]
    )

    return (
        float(difference.mean()),
        float(low),
        float(high)
    )


# --------------------------------------------------
# 5. SUMMARIZE TEST RESULTS
# --------------------------------------------------

def summarize(
    name, predictions, y, rng, results, changes
):

    raw = predictions["Raw"]

    for method, p in predictions.items():

        row = {
            "model": name,
            "method": method,
            "nll": float(nll_per_row(y, p).mean())
        }

        for fp, fn in COST_PAIRS:

            row[f"cost_{fp}_{fn}"] = float(
                cost_per_row(y, p, fp, fn).mean()
            )

        results.append(row)

        if method == "Raw":
            continue

        targets = [
            (
                "NLL", "",
                nll_per_row(y, p)
                - nll_per_row(y, raw)
            )
        ]

        for fp, fn in COST_PAIRS:

            targets.append((
                "Cost",
                f"{fp}:{fn}",
                cost_per_row(y, p, fp, fn)
                - cost_per_row(y, raw, fp, fn)
            ))

        for metric, ratio, diff in targets:

            estimate, low, high = paired_ci(
                diff, rng
            )

            changes.append({
                "model": name,
                "calibration": method,
                "metric": metric,
                "cost_ratio": ratio,
                "delta_vs_raw": estimate,
                "ci_low": low,
                "ci_high": high
            })


# --------------------------------------------------
# 6. PLOT FINAL RESULTS
# --------------------------------------------------

def plot_deltas(table, metric, path):

    subset = table[
        table["metric"] == metric
    ].copy()

    labels = [
        f"{row.model}: {row.calibration}"
        + (
            f" ({row.cost_ratio})"
            if metric == "Cost" else ""
        )
        for row in subset.itertuples(index=False)
    ]

    pos = np.arange(len(labels))

    center = subset["delta_vs_raw"].to_numpy()
    low = subset["ci_low"].to_numpy()
    high = subset["ci_high"].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, max(3.3, 0.47 * len(labels) + 1.4))
    )

    ax.errorbar(
        center,
        pos,
        xerr=[center - low, high - center],
        fmt="o",
        capsize=3
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(pos, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        f"Test {metric} change "
        "(calibrated - raw); negative is better"
    )

    ax.set_title(
        f"Adult test-set {metric} changes "
        "with paired 95% bootstrap intervals"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------
# 7. FINAL TEST EVALUATION
# --------------------------------------------------

def main():

    guard = OUT / "FINAL_TEST_DONE.txt"

    if guard.exists():
        raise RuntimeError(
            "Final test evaluation has already run. "
            "Do not reuse the test set for tuning."
        )

    model_file = OUT / "adult_fitted_models.joblib"

    if not model_file.exists():
        raise FileNotFoundError(
            "Run 03_development.py first and "
            "review development_report.txt."
        )

    # Only load model files created by your own code.
    bundle = joblib.load(model_file)

    current_hash = hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest()

    if current_hash != bundle["dataset_sha256"]:
        raise ValueError(
            "Adult CSV changed since model fitting."
        )

    df = pd.read_csv(DATA)

    y = df["income_gt_50k"].to_numpy(dtype=int)

    X = df.drop(
        columns=["income_gt_50k"]
    ).replace("?", np.nan)

    train_idx, cal_idx, test_idx = split_indices(y)

    assert (
        len(train_idx),
        len(cal_idx),
        len(test_idx)
    ) == (
        bundle["train_count"],
        bundle["calibration_count"],
        bundle["test_count"]
    )

    # All fitting and tuning are already complete.
    # Only now access the final test observations.
    X_test = X.iloc[test_idx]
    y_test = y[test_idx]

    rng = np.random.default_rng(20261201)

    all_results = []
    all_changes = []

    # ----------------------------------------------
    # EVALUATE BOTH CLASSIFIERS
    # ----------------------------------------------

    for name, model in bundle["models"].items():

        raw = model.predict_proba(X_test)[:, 1]

        if name == "Logistic regression":
            platt_scores = model.decision_function(
                X_test
            )
        else:
            platt_scores = raw

        fitted_maps = bundle["calibrators"][name]

        preds = {
            "Raw": raw,

            "Platt": fitted_maps[
                "Platt"
            ].predict_proba(
                np.asarray(platt_scores).reshape(-1, 1)
            )[:, 1],

            "Isotonic": fitted_maps[
                "Isotonic"
            ].predict(raw)
        }

        summarize(
            name,
            preds,
            y_test,
            rng,
            all_results,
            all_changes
        )

    # ----------------------------------------------
    # CREATE RESULTS TABLES
    # ----------------------------------------------

    result_table = pd.DataFrame(all_results)
    change_table = pd.DataFrame(all_changes)

    prevalence = float(np.mean(y_test))

    constant_table = pd.DataFrame([
        {
            "cost_ratio": f"{fp}:{fn}",
            "always_below_50k_cost": fn * prevalence,
            "always_above_50k_cost": fp * (1 - prevalence)
        }
        for fp, fn in COST_PAIRS
    ])

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    result_table.to_csv(
        OUT / "test_model_scores.csv",
        index=False
    )

    change_table.to_csv(
        OUT / "test_paired_changes.csv",
        index=False
    )

    constant_table.to_csv(
        OUT / "test_constant_rules.csv",
        index=False
    )

    plot_deltas(
        change_table,
        "NLL",
        OUT / "test_nll_changes.png"
    )

    plot_deltas(
        change_table,
        "Cost",
        OUT / "test_cost_changes.png"
    )

    # ----------------------------------------------
    # WRITE FINAL REPORT
    # ----------------------------------------------

    report = (
        "FINAL TEST EVALUATION - MODELS LOCKED BEFORE TEST\n"
        f"Test observations: {len(test_idx)}\n"
        "NLL clipping: [1e-6, 1-1e-6]\n"
        "95% paired bootstrap: 2000 test resamples\n\n"
        "Absolute test scores:\n"
        + result_table.round(6).to_string(index=False)
        + "\n\n"
        "Always-predict constant rules:\n"
        + constant_table.round(6).to_string(index=False)
        + "\n\n"
        "Paired calibrated-minus-raw changes:\n"
        + change_table.round(6).to_string(index=False)
        + "\n"
    )

    (OUT / "final_test_report.txt").write_text(
        report, encoding="utf-8"
    )

    guard.write_text(
        "The Adult test set has been evaluated with "
        "the previously fitted models and calibration "
        "methods. Do not revise models based on "
        "these results.\n",
        encoding="utf-8"
    )

    print("\n" + report, flush=True)

    print(
        "Saved final test results and figures. "
        "Do NOT rerun or tune based on these results."
    )


if __name__ == "__main__":
    main()