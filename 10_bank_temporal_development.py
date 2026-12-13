"""Bank Marketing TEMPORAL-split development analysis (new experiment).

Splits the rows in file order, with no shuffling:
    first 60% -> train, next 20% -> calibration, last 20% -> test.
Tunes both classifiers with forward-chaining CV inside the train
block, cross-fits calibration on the calibration block, and saves
frozen models for 11_bank_temporal_final_test_once.py.

Does NOT evaluate the temporal test block.

SAFETY: this script only IMPORTS 03_development.py. It never edits
any existing script, and every file it writes starts with
'bank_temporal_' so nothing from your earlier runs is overwritten.
"""

from pathlib import Path
from importlib import import_module
import hashlib

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

# Reuse the existing, unmodified helper functions.
adult = import_module("03_development")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bank.csv"
OUT = ROOT / "results"
SEED = 42
PREFIX = "bank_temporal_"

FINAL_GUARD = OUT / "BANK_TEMPORAL_FINAL_TEST_DONE.txt"
MODEL_FILE = OUT / f"{PREFIX}fitted_models.joblib"


def out_path(name):
    """Every file written by this script carries PREFIX."""
    return OUT / f"{PREFIX}{name}"


# --------------------------------------------------
# 1. CONTIGUOUS (TIME-ORDERED) SPLIT
# --------------------------------------------------

def temporal_indices(n):
    """60/20/20 by row position. Same block sizes as the random split."""

    n_train = int(np.floor(0.60 * n))
    n_cal = (n - n_train) // 2

    train_idx = np.arange(0, n_train)
    cal_idx = np.arange(n_train, n_train + n_cal)
    test_idx = np.arange(n_train + n_cal, n)

    return train_idx, cal_idx, test_idx


# --------------------------------------------------
# 2. MAIN
# --------------------------------------------------

def main():

    if FINAL_GUARD.exists():
        raise RuntimeError(
            "The temporal test was already evaluated; do not refit."
        )

    if not DATA.exists():
        raise FileNotFoundError("Run 07_get_bank_data.py first.")

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(DATA)

    if len(df) != 45211 or "subscribed" not in df.columns:
        raise ValueError("Unexpected Bank dataset.")

    y = df["subscribed"].to_numpy(dtype=int)
    X = df.drop(columns="subscribed")

    if X.shape[1] != 15 or "duration" in X.columns:
        raise ValueError("Expected 15 predictors without duration.")

    train_idx, cal_idx, test_idx = temporal_indices(len(df))

    # Blocks must be contiguous, ordered, and non-overlapping.
    assert train_idx[-1] + 1 == cal_idx[0]
    assert cal_idx[-1] + 1 == test_idx[0]
    assert test_idx[-1] + 1 == len(df)

    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_cal, y_cal = X.iloc[cal_idx], y[cal_idx]

    # Outcome rates are printed for train and calibration only;
    # the test block's outcomes are not examined here.
    print(
        f"Temporal split: train={len(train_idx)}, "
        f"calibration={len(cal_idx)}, test reserved={len(test_idx)}",
        flush=True
    )
    print(
        f"Positive rate: train={y_train.mean():.4f}, "
        f"calibration={y_cal.mean():.4f}",
        flush=True
    )

    # Forward-chaining CV: each validation block lies AFTER its
    # training rows. No shuffling, no stratification.
    cv = TimeSeriesSplit(n_splits=5)

    # ----------------------------------------------
    # LOGISTIC REGRESSION (same grid as the random-split run)
    # ----------------------------------------------

    logistic = Pipeline([
        ("preprocess", adult.preprocessing(X_train)),
        ("model", LogisticRegression(
            max_iter=3000, solver="lbfgs"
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

    print("Tuning temporal logistic regression ...", flush=True)
    logistic_search.fit(X_train, y_train)
    logistic = logistic_search.best_estimator_

    # ----------------------------------------------
    # RANDOM FOREST (same grid as the random-split run)
    # ----------------------------------------------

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

    print("Tuning temporal random forest ...", flush=True)
    forest_search.fit(X_train, y_train)
    forest = forest_search.best_estimator_

    # ----------------------------------------------
    # CV SUMMARY
    # ----------------------------------------------

    n_folds = cv.get_n_splits()

    def cv_summary(search):
        folds = np.array([
            -search.cv_results_[f"split{i}_test_score"][
                search.best_index_
            ]
            for i in range(n_folds)
        ])
        return (
            float(folds.mean()),
            float(folds.std(ddof=1) / np.sqrt(n_folds))
        )

    log_mean, log_se = cv_summary(logistic_search)
    forest_mean, forest_se = cv_summary(forest_search)

    print(
        f"Logistic: {logistic_search.best_params_}, "
        f"CV NLL={log_mean:.6f}, SE={log_se:.6f}", flush=True
    )
    print(
        f"Forest: {forest_search.best_params_}, "
        f"CV NLL={forest_mean:.6f}, SE={forest_se:.6f}", flush=True
    )

    # ----------------------------------------------
    # CROSS-FIT CALIBRATION ON THE CALIBRATION BLOCK
    # ----------------------------------------------
    # The development cross-fit reuses the existing function, which
    # shuffles folds INSIDE the calibration block. It is a development
    # diagnostic only. The reported test evaluation uses calibrators
    # fit on the entire calibration block, which lies strictly before
    # the test block in time.

    all_scores, all_deltas = [], []
    models, full_maps = {}, {}
    rng = np.random.default_rng(20261204)

    for name, model in [
        ("Logistic regression", logistic),
        ("Random forest", forest)
    ]:

        print(f"Cross-fitting {name} calibration ...", flush=True)

        raw, platt_scores = adult.model_scores(model, X_cal, name)

        crossfit = adult.cross_fit_calibrators(
            raw, platt_scores, y_cal
        )

        adult.summarize_predictions(
            name, crossfit, y_cal, rng, all_deltas, all_scores
        )

        full_maps[name] = {
            "Platt": adult.fit_platt(platt_scores, y_cal),
            "Isotonic": adult.fit_isotonic(raw, y_cal)
        }
        models[name] = model

    scores = pd.DataFrame(all_scores)
    deltas = pd.DataFrame(all_deltas)

    prevalence = float(y_cal.mean())
    constants = pd.DataFrame([
        {
            "cost_ratio": f"{fp}:{fn}",
            "always_no_cost": fn * prevalence,
            "always_yes_cost": fp * (1 - prevalence)
        }
        for fp, fn in adult.COST_PAIRS
    ])

    # ----------------------------------------------
    # SAVE (all names start with bank_temporal_)
    # ----------------------------------------------

    scores.to_csv(
        out_path("development_crossfit_scores.csv"), index=False
    )
    deltas.to_csv(
        out_path("development_paired_changes.csv"), index=False
    )
    constants.to_csv(
        out_path("development_constant_rules.csv"), index=False
    )
    pd.DataFrame(logistic_search.cv_results_).to_csv(
        out_path("logistic_cv_grid.csv"), index=False
    )
    pd.DataFrame(forest_search.cv_results_).to_csv(
        out_path("forest_cv_grid.csv"), index=False
    )

    bundle = {
        "dataset_sha256": hashlib.sha256(
            DATA.read_bytes()
        ).hexdigest(),
        "seed": SEED,
        "split": "temporal 60/20/20 by row order",
        "train_count": len(train_idx),
        "calibration_count": len(cal_idx),
        "test_count": len(test_idx),
        "test_start": int(test_idx[0]),
        "logistic_params": logistic_search.best_params_,
        "forest_params": forest_search.best_params_,
        "logistic_cv_mean_nll": log_mean,
        "logistic_cv_se": log_se,
        "forest_cv_mean_nll": forest_mean,
        "forest_cv_se": forest_se,
        "sklearn_version": sklearn.__version__,
        "models": models,
        "calibrators": full_maps
    }

    joblib.dump(bundle, MODEL_FILE, compress=3)

    report = (
        "BANK TEMPORAL DEVELOPMENT ONLY; TEST BLOCK UNTOUCHED\n"
        f"Train/cal/test: {len(train_idx)}/{len(cal_idx)}/"
        f"{len(test_idx)} (contiguous, row order)\n"
        f"Logistic: {logistic_search.best_params_}, "
        f"forward-chaining CV NLL={log_mean:.6f}, SE={log_se:.6f}\n"
        f"Forest: {forest_search.best_params_}, "
        f"forward-chaining CV NLL={forest_mean:.6f}, "
        f"SE={forest_se:.6f}\n"
        "NLL clipped to [1e-6, 1-1e-6].\n\n"
        "CROSS-FITTED SCORES (calibration block):\n"
        + scores.round(6).to_string(index=False)
        + "\n\nCONSTANT-DECISION BENCHMARKS:\n"
        + constants.round(6).to_string(index=False)
        + "\n\nPAIRED CALIBRATED-MINUS-RAW CHANGES:\n"
        + deltas.round(6).to_string(index=False)
        + "\n"
    )

    out_path("development_report.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report, flush=True)
    print(
        "Development complete. Review the report, then run "
        "11_bank_temporal_final_test_once.py exactly once.",
        flush=True
    )


if __name__ == "__main__":
    main()