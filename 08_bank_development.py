
"""Bank Marketing development analysis.

Tunes both classifiers, cross-fits calibration, and
computes development NLL, costs, and paired bootstrap CIs.

Does NOT evaluate the independent Bank test set.
"""

from pathlib import Path
from importlib import import_module
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


# Reuse the validated Adult analysis functions.
adult = import_module("03_development")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bank.csv"
OUT = ROOT / "results"
SEED = 42


# --------------------------------------------------
# 1. PLOT DEVELOPMENT COMPARISONS
# --------------------------------------------------

def plot_changes(table, metric, path):

    subset = table.loc[table["metric"] == metric]

    labels = []

    for row in subset.itertuples(index=False):

        label = f"{row.model}: {row.calibration}"

        if metric == "Cost":
            label += f" ({row.cost_ratio})"

        labels.append(label)

    center = subset["delta_vs_raw"].to_numpy()
    low = subset["ci_low"].to_numpy()
    high = subset["ci_high"].to_numpy()

    pos = np.arange(len(labels))

    fig, ax = plt.subplots(
        figsize=(8, max(3.4, 0.47 * len(labels) + 1.4))
    )

    ax.errorbar(
        center, pos,
        xerr=[center - low, high - center],
        fmt="o", capsize=3
    )

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Calibrated minus raw; negative is better"
    )

    ax.set_title(
        f"Bank: Cross-Fitted {metric} Changes (95% CI)",
        fontsize=12
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------
# 2. LOAD AND SPLIT THE BANK DATA
# --------------------------------------------------

def main():

    if (OUT / "BANK_FINAL_TEST_DONE.txt").exists():
        raise RuntimeError(
            "Bank test was already evaluated; do not refit."
        )

    if not DATA.exists():
        raise FileNotFoundError(
            "Run 07_get_bank_data.py first."
        )

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(DATA)

    if len(df) != 45211 or "subscribed" not in df.columns:
        raise ValueError("Unexpected Bank dataset.")

    y = df["subscribed"].to_numpy(dtype=int)
    X = df.drop(columns="subscribed")

    if X.shape[1] != 15 or "duration" in X.columns:
        raise ValueError(
            "Expected 15 predictors without duration."
        )

    train_idx, cal_idx, test_idx = adult.split_indices(y)

    X_train = X.iloc[train_idx]
    y_train = y[train_idx]

    X_cal = X.iloc[cal_idx]
    y_cal = y[cal_idx]

    print(
        f"Bank train={len(train_idx)}, "
        f"calibration={len(cal_idx)}, "
        f"test reserved={len(test_idx)}",
        flush=True
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    # --------------------------------------------------
    # 3. TUNE LOGISTIC REGRESSION
    # --------------------------------------------------

    logistic = Pipeline([
        ("preprocess", adult.preprocessing(X_train)),
        ("model", LogisticRegression(
            max_iter=3000,
            solver="lbfgs"
        ))
    ])

    logistic_search = GridSearchCV(
        logistic,
        {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring=adult.clipped_neg_nll,
        refit=True,
        n_jobs=1,
        verbose=1
    )

    print(
        "Tuning Bank logistic regression (30 CV fits)...",
        flush=True
    )

    logistic_search.fit(X_train, y_train)
    logistic = logistic_search.best_estimator_

    # --------------------------------------------------
    # 4. TUNE RANDOM FOREST
    # --------------------------------------------------

    forest = Pipeline([
        ("preprocess", adult.preprocessing(X_train)),
        ("model", RandomForestClassifier(
            n_estimators=150,
            random_state=SEED,
            n_jobs=-1
        ))
    ])

    forest_search = GridSearchCV(
        forest,
        {
            "model__max_depth": [8, 16, None],
            "model__min_samples_leaf": [2, 10]
        },
        cv=cv,
        scoring=adult.clipped_neg_nll,
        refit=True,
        n_jobs=1,
        verbose=1
    )

    print(
        "Tuning Bank random forest (30 CV fits)...",
        flush=True
    )

    forest_search.fit(X_train, y_train)
    forest = forest_search.best_estimator_

    # --------------------------------------------------
    # 5. REPORT CROSS-VALIDATION RESULTS
    # --------------------------------------------------

    def cv_summary(search):

        folds = np.array([
            -search.cv_results_[
                f"split{i}_test_score"
            ][search.best_index_]
            for i in range(5)
        ])

        mean = float(folds.mean())
        se = float(folds.std(ddof=1) / np.sqrt(5))

        return mean, se

    log_mean, log_se = cv_summary(logistic_search)
    forest_mean, forest_se = cv_summary(forest_search)

    print(
        f"Logistic: {logistic_search.best_params_}, "
        f"CV NLL={log_mean:.6f}, SE={log_se:.6f}",
        flush=True
    )

    print(
        f"Forest: {forest_search.best_params_}, "
        f"CV NLL={forest_mean:.6f}, SE={forest_se:.6f}",
        flush=True
    )

    # --------------------------------------------------
    # 6. CROSS-FIT PLATT AND ISOTONIC CALIBRATION
    # --------------------------------------------------

    all_scores = []
    all_deltas = []

    models = {}
    full_maps = {}

    rng = np.random.default_rng(20261129)

    for name, model in [
        ("Logistic regression", logistic),
        ("Random forest", forest)
    ]:

        print(
            f"Cross-fitting {name} calibration...",
            flush=True
        )

        raw, platt_scores = adult.model_scores(
            model, X_cal, name
        )

        crossfit = adult.cross_fit_calibrators(
            raw, platt_scores, y_cal
        )

        adult.summarize_predictions(
            name,
            crossfit,
            y_cal,
            rng,
            all_deltas,
            all_scores
        )

        # Save calibrators fitted on all calibration rows
        # only after cross-fitted development evaluation.
        full_maps[name] = {
            "Platt": adult.fit_platt(
                platt_scores, y_cal
            ),
            "Isotonic": adult.fit_isotonic(
                raw, y_cal
            )
        }

        models[name] = model

    # --------------------------------------------------
    # 7. CONSTANT-DECISION BENCHMARKS
    # --------------------------------------------------

    scores = pd.DataFrame(all_scores)
    deltas = pd.DataFrame(all_deltas)

    positive_rate = float(y_cal.mean())

    constant_rows = pd.DataFrame([
        {
            "cost_ratio": f"{fp}:{fn}",
            "always_no_cost": fn * positive_rate,
            "always_yes_cost": fp * (1 - positive_rate)
        }
        for fp, fn in adult.COST_PAIRS
    ])

    # --------------------------------------------------
    # 8. SAVE DEVELOPMENT RESULTS
    # --------------------------------------------------

    scores.to_csv(
        OUT / "bank_development_crossfit_scores.csv",
        index=False
    )

    deltas.to_csv(
        OUT / "bank_development_paired_changes.csv",
        index=False
    )

    constant_rows.to_csv(
        OUT / "bank_development_constant_rules.csv",
        index=False
    )

    pd.DataFrame(logistic_search.cv_results_).to_csv(
        OUT / "bank_logistic_cv_grid.csv",
        index=False
    )

    pd.DataFrame(forest_search.cv_results_).to_csv(
        OUT / "bank_forest_cv_grid.csv",
        index=False
    )

    plot_changes(
        deltas,
        "NLL",
        OUT / "bank_development_nll_changes.png"
    )

    plot_changes(
        deltas,
        "Cost",
        OUT / "bank_development_cost_changes.png"
    )

    # Save frozen models for later independent testing.
    bundle = {
        "dataset_sha256": hashlib.sha256(
            DATA.read_bytes()
        ).hexdigest(),
        "seed": SEED,
        "train_count": len(train_idx),
        "calibration_count": len(cal_idx),
        "test_count": len(test_idx),
        "logistic_params": logistic_search.best_params_,
        "forest_params": forest_search.best_params_,
        "logistic_cv_mean_nll": log_mean,
        "logistic_cv_se": log_se,
        "forest_cv_mean_nll": forest_mean,
        "forest_cv_se": forest_se,
        "models": models,
        "calibrators": full_maps
    }

    joblib.dump(
        bundle,
        OUT / "bank_fitted_models.joblib",
        compress=3
    )

    # --------------------------------------------------
    # 9. WRITE THE DEVELOPMENT REPORT
    # --------------------------------------------------

    report = (
        "BANK DEVELOPMENT ONLY; TEST SET UNTOUCHED\n"
        f"Train/cal/test: {len(train_idx)}/"
        f"{len(cal_idx)}/{len(test_idx)}\n"
        f"Logistic: {logistic_search.best_params_}, "
        f"mean CV NLL={log_mean:.6f}, SE={log_se:.6f}\n"
        f"Forest: {forest_search.best_params_}, "
        f"mean CV NLL={forest_mean:.6f}, SE={forest_se:.6f}\n"
        "NLL clipped to [1e-6, 1-1e-6].\n"
        "Calibration cross-fitted on 5 folds; "
        "paired bootstrap 1000 resamples.\n\n"
        "CROSS-FITTED SCORES:\n"
        + scores.round(6).to_string(index=False)
        + "\n\nCONSTANT-DECISION BENCHMARKS:\n"
        + constant_rows.round(6).to_string(index=False)
        + "\n\nPAIRED CALIBRATED-MINUS-RAW CHANGES:\n"
        + deltas.round(6).to_string(index=False)
        + "\n"
    )

    (OUT / "bank_development_report.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report, flush=True)

    print(
        "Development complete. "
        "DO NOT evaluate Bank test set yet.",
        flush=True
    )


if __name__ == "__main__":
    main()
