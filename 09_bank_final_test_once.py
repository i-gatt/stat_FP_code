"""One-time independent Bank Marketing test evaluation.

Uses only the models and calibration maps saved by
08_bank_development.py. No refitting or tuning.
"""

from pathlib import Path
from importlib import import_module
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse the Adult split and evaluation functions.
adult_final = import_module("04_final_test_once")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bank.csv"
OUT = ROOT / "results"
MODEL_FILE = OUT / "bank_fitted_models.joblib"
DONE = OUT / "BANK_FINAL_TEST_DONE.txt"

N_BOOT = 2000
BATCH = 20
COST_PAIRS = [(1, 1), (1, 5), (5, 1)]


# --------------------------------------------------
# 1. PLOT PAIRED CHANGES
# --------------------------------------------------

def plot_changes(changes, metric, destination):

    sub = changes.loc[
        changes["metric"] == metric
    ].copy()

    labels = []

    for row in sub.itertuples(index=False):
        label = f"{row.model}: {row.calibration}"

        if metric == "Cost":
            label += f" ({row.cost_ratio})"

        labels.append(label)

    centers = sub["delta_vs_raw"].to_numpy(dtype=float)
    lower = sub["ci_low"].to_numpy(dtype=float)
    upper = sub["ci_high"].to_numpy(dtype=float)
    positions = np.arange(len(labels))

    fig, ax = plt.subplots(
        figsize=(8, max(3.5, 0.46 * len(labels) + 1.5))
    )

    ax.errorbar(
        centers,
        positions,
        xerr=np.vstack([
            centers - lower,
            upper - centers
        ]),
        fmt="o",
        capsize=3
    )

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Calibrated - raw (negative favors calibration)"
    )

    ax.set_title(
        f"Bank: Test {metric} Changes (95% CI)",
        fontsize=12
    )

    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


# --------------------------------------------------
# 2. LOAD FROZEN MODELS AND VERIFY DATA
# --------------------------------------------------

def main():

    if DONE.exists():
        raise RuntimeError(
            "Bank final test has already been evaluated. "
            "Do not rerun it or tune models using its results."
        )

    if not DATA.exists():
        raise FileNotFoundError(
            "Missing data/bank.csv. "
            "Run 07_get_bank_data.py first."
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Missing bank_fitted_models.joblib. "
            "Run 08_bank_development.py first."
        )

    # Load only model files created by your own scripts.
    bundle = joblib.load(MODEL_FILE)

    actual_hash = hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest()

    if actual_hash != bundle["dataset_sha256"]:
        raise RuntimeError(
            "bank.csv differs from the development dataset."
        )

    df = pd.read_csv(DATA)

    if len(df) != 45211 or "subscribed" not in df.columns:
        raise ValueError(
            "Unexpected Bank data; expected 45,211 rows."
        )

    X = df.drop(columns="subscribed")
    y = df["subscribed"].to_numpy(dtype=int)

    if X.shape[1] != 15 or "duration" in X.columns:
        raise ValueError(
            "Expected exactly 15 predictors without duration."
        )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Expected binary subscribed outcome."
        )

    train_idx, cal_idx, test_idx = (
        adult_final.split_indices(y)
    )

    if (
        len(train_idx),
        len(cal_idx),
        len(test_idx)
    ) != (
        bundle["train_count"],
        bundle["calibration_count"],
        bundle["test_count"]
    ):
        raise RuntimeError(
            "Partition sizes differ from development."
        )

    if bundle["seed"] != 42:
        raise RuntimeError(
            "Unexpected random split seed."
        )

    # Only now access the independent test observations.
    X_test = X.iloc[test_idx]
    y_test = y[test_idx]

    vectors = {}
    absolute_specs = []
    difference_specs = []
    constant_specs = []
    score_rows = []


    # --------------------------------------------------
    # 3. EVALUATE BOTH CLASSIFIERS
    # --------------------------------------------------

    for name in [
        "Logistic regression",
        "Random forest"
    ]:

        model = bundle["models"][name]
        maps = bundle["calibrators"][name]

        raw = model.predict_proba(X_test)[:, 1]

        if name == "Logistic regression":
            platt_input = model.decision_function(X_test)
        else:
            platt_input = raw

        predictions = {
            "Raw": raw,

            "Platt": maps["Platt"].predict_proba(
                np.asarray(platt_input).reshape(-1, 1)
            )[:, 1],

            "Isotonic": maps["Isotonic"].predict(raw)
        }

        # Compute the raw model's per-row losses.
        raw_metrics = {
            ("NLL", ""): adult_final.nll_per_row(
                y_test, raw
            )
        }

        for fp, fn in COST_PAIRS:
            ratio = f"{fp}:{fn}"

            raw_metrics[("Cost", ratio)] = (
                adult_final.cost_per_row(
                    y_test, raw, fp, fn
                )
            )

        # Evaluate raw, Platt, and isotonic probabilities.
        for method, p in predictions.items():

            metrics = {
                ("NLL", ""): adult_final.nll_per_row(
                    y_test, p
                )
            }

            for fp, fn in COST_PAIRS:
                ratio = f"{fp}:{fn}"

                metrics[("Cost", ratio)] = (
                    adult_final.cost_per_row(
                        y_test, p, fp, fn
                    )
                )

            row = {
                "model": name,
                "method": method
            }

            for (metric, ratio), losses in metrics.items():

                key = (
                    "absolute",
                    name,
                    method,
                    metric,
                    ratio
                )

                vectors[key] = np.asarray(
                    losses, dtype=float
                )

                absolute_specs.append(
                    (name, method, metric, ratio, key)
                )

                if metric == "NLL":
                    column = "nll"
                else:
                    column = (
                        "cost_" + ratio.replace(":", "_")
                    )

                row[column] = float(vectors[key].mean())

                if method != "Raw":

                    difference_key = (
                        "difference",
                        name,
                        method,
                        metric,
                        ratio
                    )

                    vectors[difference_key] = (
                        vectors[key]
                        - np.asarray(
                            raw_metrics[(metric, ratio)]
                        )
                    )

                    difference_specs.append(
                        (
                            name,
                            method,
                            metric,
                            ratio,
                            difference_key
                        )
                    )

            score_rows.append(row)


    # --------------------------------------------------
    # 4. CONSTANT-DECISION BENCHMARKS
    # --------------------------------------------------

    constant_rows = []

    for fp, fn in COST_PAIRS:

        ratio = f"{fp}:{fn}"

        # Always predict no subscription.
        always_no = fn * (y_test == 1).astype(float)

        # Always predict subscription.
        always_yes = fp * (y_test == 0).astype(float)

        constant_rows.append({
            "cost_ratio": ratio,
            "always_no_cost": float(always_no.mean()),
            "always_yes_cost": float(always_yes.mean())
        })

        for label, losses in [
            ("Always no", always_no),
            ("Always yes", always_yes)
        ]:

            key = ("constant", label, ratio)

            vectors[key] = losses
            constant_specs.append(
                (label, ratio, key)
            )


    # --------------------------------------------------
    # 5. PAIRED BOOTSTRAP CONFIDENCE INTERVALS
    # --------------------------------------------------

    # All statistics use the same resampled test rows.
    # This preserves pairing between model predictions.

    keys = list(vectors)

    positions = {
        key: i for i, key in enumerate(keys)
    }

    matrix = np.column_stack([
        vectors[key] for key in keys
    ])

    if not np.isfinite(matrix).all():
        raise RuntimeError(
            "Nonfinite test losses detected."
        )

    if matrix.shape[0] != len(test_idx):
        raise RuntimeError(
            "Incorrect number of test loss observations."
        )

    rng = np.random.default_rng(20261129)

    bootstrap_means = np.empty(
        (N_BOOT, matrix.shape[1])
    )

    for start in range(0, N_BOOT, BATCH):

        count = min(BATCH, N_BOOT - start)

        draws = rng.integers(
            0,
            len(test_idx),
            size=(count, len(test_idx))
        )

        bootstrap_means[start:start + count] = (
            matrix[draws].mean(axis=1)
        )

    point_means = matrix.mean(axis=0)

    lower = np.percentile(
        bootstrap_means, 2.5, axis=0
    )

    upper = np.percentile(
        bootstrap_means, 97.5, axis=0
    )

    def estimate(key):

        i = positions[key]

        return (
            float(point_means[i]),
            float(lower[i]),
            float(upper[i])
        )


    # --------------------------------------------------
    # 6. BUILD RESULTS TABLES
    # --------------------------------------------------

    absolute_rows = []

    for model, method, metric, ratio, key in absolute_specs:

        avg, lo, hi = estimate(key)

        absolute_rows.append({
            "model": model,
            "method": method,
            "metric": metric,
            "cost_ratio": ratio,
            "estimate": avg,
            "ci_low": lo,
            "ci_high": hi
        })

    change_rows = []

    for model, method, metric, ratio, key in difference_specs:

        avg, lo, hi = estimate(key)

        change_rows.append({
            "model": model,
            "calibration": method,
            "metric": metric,
            "cost_ratio": ratio,
            "delta_vs_raw": avg,
            "ci_low": lo,
            "ci_high": hi
        })

    constant_interval_rows = []

    for rule, ratio, key in constant_specs:

        avg, lo, hi = estimate(key)

        constant_interval_rows.append({
            "rule": rule,
            "cost_ratio": ratio,
            "estimate": avg,
            "ci_low": lo,
            "ci_high": hi
        })

    scores = pd.DataFrame(score_rows)
    changes = pd.DataFrame(change_rows)
    absolute = pd.DataFrame(absolute_rows)
    constants = pd.DataFrame(constant_rows)
    constant_intervals = pd.DataFrame(
        constant_interval_rows
    )


    # --------------------------------------------------
    # 7. SAVE RESULTS AND FIGURES
    # --------------------------------------------------

    OUT.mkdir(exist_ok=True)

    scores.to_csv(
        OUT / "bank_test_model_scores.csv",
        index=False
    )

    changes.to_csv(
        OUT / "bank_test_paired_changes.csv",
        index=False
    )

    absolute.to_csv(
        OUT / "bank_test_absolute_intervals.csv",
        index=False
    )

    constants.to_csv(
        OUT / "bank_test_constant_rules.csv",
        index=False
    )

    constant_intervals.to_csv(
        OUT / "bank_test_constant_intervals.csv",
        index=False
    )

    plot_changes(
        changes,
        "NLL",
        OUT / "bank_test_nll_changes.png"
    )

    plot_changes(
        changes,
        "Cost",
        OUT / "bank_test_cost_changes.png"
    )


    # --------------------------------------------------
    # 8. WRITE FINAL REPORT
    # --------------------------------------------------

    report = (
        "BANK INDEPENDENT FINAL TEST - NO REFITTING\n"
        f"Test observations: {len(test_idx)}\n"
        "NLL clipping: [1e-6, 1-1e-6]\n"
        f"Bootstrap: {N_BOOT} paired test resamples, "
        "95% percentile CIs\n"
        f"Logistic: {bundle['logistic_params']}\n"
        f"Forest: {bundle['forest_params']}\n\n"
        "ABSOLUTE TEST SCORES:\n"
        + scores.round(6).to_string(index=False)
        + "\n\nABSOLUTE SCORE 95% CIs:\n"
        + absolute.round(6).to_string(index=False)
        + "\n\nCONSTANT-DECISION BENCHMARKS:\n"
        + constant_intervals.round(6).to_string(index=False)
        + "\n\nPAIRED CALIBRATED-MINUS-RAW CHANGES:\n"
        + changes.round(6).to_string(index=False)
        + "\n"
    )

    (
        OUT / "bank_final_test_report.txt"
    ).write_text(
        report,
        encoding="utf-8"
    )

    DONE.write_text(
        "Bank independent test set evaluated using "
        "frozen development models. Do not tune or "
        "repeat the test evaluation.\n",
        encoding="utf-8"
    )

    print("\n" + report, flush=True)

    print(
        "Saved Bank final results. "
        "Do not rerun this script."
    )


if __name__ == "__main__":
    main()
