"""One-time TEMPORAL Bank Marketing test evaluation.

Uses only the frozen models and calibration maps saved by
10_bank_temporal_development.py. No refitting or tuning.

Reports, for the final 20% of rows (in file order):
  - absolute NLL and costs with 95% bootstrap CIs
  - calibrated-minus-raw paired changes with 95% CIs
  - forest-minus-logistic paired differences with 95% CIs
  - constant-decision benchmarks with 95% CIs

SAFETY: this script only IMPORTS 03_development.py,
04_final_test_once.py and 10_bank_temporal_development.py. It never
edits them. Every file it writes starts with 'bank_temporal_'.
"""

from pathlib import Path
from importlib import import_module
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

adult = import_module("03_development")
final = import_module("04_final_test_once")
dev = import_module("10_bank_temporal_development")

ROOT = Path(__file__).resolve().parent
DATA = dev.DATA
OUT = dev.OUT
MODEL_FILE = dev.MODEL_FILE
DONE = dev.FINAL_GUARD

N_BOOT = 2000
BATCH = 20
BOOT_SEED = 20261205
COST_PAIRS = final.COST_PAIRS
MODELS = ["Logistic regression", "Random forest"]
METHODS = ["Raw", "Platt", "Isotonic"]
METRICS = [("NLL", "")] + [
    ("Cost", f"{fp}:{fn}") for fp, fn in COST_PAIRS
]


# --------------------------------------------------
# 1. PLOT PAIRED CHANGES
# --------------------------------------------------

def plot_changes(changes, metric, destination):

    sub = changes.loc[changes["metric"] == metric].copy()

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
        centers, positions,
        xerr=np.vstack([centers - lower, upper - centers]),
        fmt="o", capsize=3
    )
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Calibrated - raw (negative favors calibration)"
    )
    ax.set_title(
        f"Bank (temporal split): Test {metric} Changes (95% CI)",
        fontsize=12
    )

    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


# --------------------------------------------------
# 2. MAIN
# --------------------------------------------------

def main():

    if DONE.exists():
        raise RuntimeError(
            "Temporal test already evaluated. Do not rerun it or "
            "tune anything using its results."
        )

    if not DATA.exists():
        raise FileNotFoundError("Missing data/bank.csv.")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Missing temporal models. Run "
            "10_bank_temporal_development.py first."
        )

    # Load only model files created by your own scripts.
    bundle = joblib.load(MODEL_FILE)

    if hashlib.sha256(DATA.read_bytes()).hexdigest() != (
        bundle["dataset_sha256"]
    ):
        raise RuntimeError(
            "bank.csv differs from the development dataset."
        )

    df = pd.read_csv(DATA)

    if len(df) != 45211 or "subscribed" not in df.columns:
        raise ValueError("Unexpected Bank data.")

    X = df.drop(columns="subscribed")
    y = df["subscribed"].to_numpy(dtype=int)

    if X.shape[1] != 15 or "duration" in X.columns:
        raise ValueError(
            "Expected exactly 15 predictors without duration."
        )

    train_idx, cal_idx, test_idx = dev.temporal_indices(len(df))

    if (
        len(train_idx), len(cal_idx), len(test_idx)
    ) != (
        bundle["train_count"],
        bundle["calibration_count"],
        bundle["test_count"]
    ) or int(test_idx[0]) != bundle["test_start"]:
        raise RuntimeError("Partitions differ from development.")

    # Only now access the temporal test block.
    X_test = X.iloc[test_idx]
    y_test = y[test_idx]

    # --------------------------------------------------
    # 3. PER-ROW LOSSES FOR EVERY CONFIGURATION
    # --------------------------------------------------

    vectors = {}
    score_rows = []

    for name in MODELS:

        model = bundle["models"][name]
        maps = bundle["calibrators"][name]

        raw, platt_input = adult.model_scores(model, X_test, name)

        probabilities = {
            "Raw": raw,
            "Platt": maps["Platt"].predict_proba(
                platt_input.reshape(-1, 1)
            )[:, 1],
            "Isotonic": maps["Isotonic"].predict(raw)
        }

        for method, p in probabilities.items():

            row = {"model": name, "method": method}

            nll = final.nll_per_row(y_test, p).astype(float)
            vectors[("abs", name, method, "NLL", "")] = nll
            row["nll"] = float(nll.mean())

            for fp, fn in COST_PAIRS:
                ratio = f"{fp}:{fn}"
                cost = final.cost_per_row(
                    y_test, p, fp, fn
                ).astype(float)
                vectors[("abs", name, method, "Cost", ratio)] = cost
                row[f"cost_{fp}_{fn}"] = float(cost.mean())

            score_rows.append(row)

    # Calibrated minus raw (same model, same test rows).
    for name in MODELS:
        for method in ["Platt", "Isotonic"]:
            for metric, ratio in METRICS:
                vectors[("delta", name, method, metric, ratio)] = (
                    vectors[("abs", name, method, metric, ratio)]
                    - vectors[("abs", name, "Raw", metric, ratio)]
                )

    # Forest minus logistic (same calibration method, same rows).
    for method in METHODS:
        for metric, ratio in METRICS:
            vectors[("cmp", method, metric, ratio)] = (
                vectors[("abs", "Random forest",
                         method, metric, ratio)]
                - vectors[("abs", "Logistic regression",
                           method, metric, ratio)]
            )

    # Constant-decision benchmarks.
    for fp, fn in COST_PAIRS:
        ratio = f"{fp}:{fn}"
        vectors[("const", "Always no", ratio)] = (
            fn * (y_test == 1)
        ).astype(float)
        vectors[("const", "Always yes", ratio)] = (
            fp * (y_test == 0)
        ).astype(float)

    # --------------------------------------------------
    # 4. PAIRED BOOTSTRAP (shared resamples for every statistic)
    # --------------------------------------------------

    keys = list(vectors)
    position = {key: i for i, key in enumerate(keys)}
    matrix = np.column_stack([vectors[key] for key in keys])

    if not np.isfinite(matrix).all():
        raise RuntimeError("Nonfinite test losses detected.")

    if matrix.shape[0] != len(test_idx):
        raise RuntimeError("Wrong number of test loss rows.")

    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty((N_BOOT, matrix.shape[1]))

    for start in range(0, N_BOOT, BATCH):
        count = min(BATCH, N_BOOT - start)
        draws = rng.integers(
            0, len(test_idx), size=(count, len(test_idx))
        )
        boot[start:start + count] = matrix[draws].mean(axis=1)

    point = matrix.mean(axis=0)
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)

    def estimate(key):
        i = position[key]
        return float(point[i]), float(lower[i]), float(upper[i])

    # --------------------------------------------------
    # 5. TABLES
    # --------------------------------------------------

    absolute_rows = []
    for name in MODELS:
        for method in METHODS:
            for metric, ratio in METRICS:
                est, lo, hi = estimate(
                    ("abs", name, method, metric, ratio)
                )
                absolute_rows.append({
                    "model": name, "method": method,
                    "metric": metric, "cost_ratio": ratio,
                    "estimate": est, "ci_low": lo, "ci_high": hi
                })

    change_rows = []
    for name in MODELS:
        for method in ["Platt", "Isotonic"]:
            for metric, ratio in METRICS:
                est, lo, hi = estimate(
                    ("delta", name, method, metric, ratio)
                )
                change_rows.append({
                    "model": name, "calibration": method,
                    "metric": metric, "cost_ratio": ratio,
                    "delta_vs_raw": est,
                    "ci_low": lo, "ci_high": hi
                })

    comparison_rows = []
    for method in METHODS:
        for metric, ratio in METRICS:
            est, lo, hi = estimate(("cmp", method, metric, ratio))
            comparison_rows.append({
                "method": method, "metric": metric,
                "cost_ratio": ratio,
                "forest_minus_logistic": est,
                "ci_low": lo, "ci_high": hi
            })

    constant_rows = []
    for rule in ["Always no", "Always yes"]:
        for fp, fn in COST_PAIRS:
            ratio = f"{fp}:{fn}"
            est, lo, hi = estimate(("const", rule, ratio))
            constant_rows.append({
                "rule": rule, "cost_ratio": ratio,
                "estimate": est, "ci_low": lo, "ci_high": hi
            })

    scores = pd.DataFrame(score_rows)
    absolute = pd.DataFrame(absolute_rows)
    changes = pd.DataFrame(change_rows)
    comparison = pd.DataFrame(comparison_rows)
    constants = pd.DataFrame(constant_rows)

    # --------------------------------------------------
    # 6. SAVE (all names start with bank_temporal_)
    # --------------------------------------------------

    OUT.mkdir(exist_ok=True)

    scores.to_csv(dev.out_path("test_model_scores.csv"), index=False)
    absolute.to_csv(
        dev.out_path("test_absolute_intervals.csv"), index=False
    )
    changes.to_csv(
        dev.out_path("test_paired_changes.csv"), index=False
    )
    comparison.to_csv(
        dev.out_path("test_model_comparison.csv"), index=False
    )
    constants.to_csv(
        dev.out_path("test_constant_intervals.csv"), index=False
    )

    plot_changes(
        changes, "NLL", dev.out_path("test_nll_changes.png")
    )
    plot_changes(
        changes, "Cost", dev.out_path("test_cost_changes.png")
    )

    report = (
        "BANK TEMPORAL INDEPENDENT FINAL TEST - NO REFITTING\n"
        f"Test observations: {len(test_idx)} "
        "(last 20% of rows in file order)\n"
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
        + constants.round(6).to_string(index=False)
        + "\n\nPAIRED CALIBRATED-MINUS-RAW CHANGES:\n"
        + changes.round(6).to_string(index=False)
        + "\n\nPAIRED FOREST-MINUS-LOGISTIC DIFFERENCES:\n"
        + comparison.round(6).to_string(index=False)
        + "\n"
    )

    dev.out_path("final_test_report.txt").write_text(
        report, encoding="utf-8"
    )

    DONE.write_text(
        "Bank temporal test block evaluated with frozen "
        "development models. Do not tune or repeat.\n",
        encoding="utf-8"
    )

    print("\n" + report, flush=True)
    print(
        "Saved temporal Bank results. Do not rerun this script.",
        flush=True
    )


if __name__ == "__main__":
    main()