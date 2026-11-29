"""Adult calibration project: development analysis.

This script tunes the random forest, cross-fits the calibration
methods, and evaluates development-stage NLL and costs.

It does NOT evaluate the held-out test set.
"""

from pathlib import Path
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "adult.csv"
OUT = ROOT / "results"

SEED = 42
CV_FOLDS = 5
EPS = 1e-6

COST_PAIRS = [(1, 1), (1, 5), (5, 1)]
BOOTSTRAP_SAMPLES = 1000


# --------------------------------------------------
# 2. RECREATE THE ORIGINAL DATA SPLIT
# --------------------------------------------------

def split_indices(y):
    """Recreate the original stratified 60/20/20 split."""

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
# 3. PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocessing(X):

    numeric = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = X.columns.difference(
        numeric, sort=False
    ).tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", num_pipe, numeric),
        ("categorical", cat_pipe, categorical)
    ])


# --------------------------------------------------
# 4. CALIBRATION METHODS
# --------------------------------------------------

def fit_platt(scores, y):
    """Fit logistic calibration to classifier scores."""

    mapper = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=3000
    )

    mapper.fit(
        np.asarray(scores).reshape(-1, 1),
        np.asarray(y)
    )

    return mapper


def fit_isotonic(raw_p, y):
    """Fit a nondecreasing calibration map."""

    mapper = IsotonicRegression(
        out_of_bounds="clip"
    )

    mapper.fit(
        np.asarray(raw_p),
        np.asarray(y)
    )

    return mapper


def model_scores(model, X, name):
    """Obtain raw probabilities and Platt inputs."""

    raw = model.predict_proba(X)[:, 1]

    if name == "Logistic regression":
        platt_scores = model.decision_function(X)
    else:
        # Random forests do not have decision_function.
        platt_scores = raw

    return np.asarray(raw), np.asarray(platt_scores)


# --------------------------------------------------
# 5. CROSS-FITTED CALIBRATION
# --------------------------------------------------

def cross_fit_calibrators(raw, platt_scores, y):
    """
    Fit calibration functions on four folds and
    predict on the remaining fold.
    """

    y = np.asarray(y)

    platt_oof = np.full(len(y), np.nan)
    iso_oof = np.full(len(y), np.nan)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    for fit, heldout in cv.split(np.zeros(len(y)), y):

        # Fit Platt scaling on four calibration folds
        platt = fit_platt(
            platt_scores[fit],
            y[fit]
        )

        # Fit isotonic regression on four folds
        iso = fit_isotonic(
            raw[fit],
            y[fit]
        )

        # Predict using the held-out fifth
        platt_oof[heldout] = platt.predict_proba(
            platt_scores[heldout].reshape(-1, 1)
        )[:, 1]

        iso_oof[heldout] = iso.predict(
            raw[heldout]
        )

    assert np.isfinite(platt_oof).all()
    assert np.isfinite(iso_oof).all()

    return {
        "Raw": raw,
        "Platt": platt_oof,
        "Isotonic": iso_oof
    }


# --------------------------------------------------
# 6. EVALUATION METRICS
# --------------------------------------------------

def nll_per_row(y, p):
    """Calculate NLL contribution for each observation."""

    # Prevent log(0), which would produce infinite NLL.
    p = np.clip(np.asarray(p), EPS, 1 - EPS)

    y = np.asarray(y)

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def cost_per_row(y, p, fp, fn):
    """Calculate classification cost for each observation."""

    y = np.asarray(y)

    threshold = fp / (fp + fn)

    predicted = np.asarray(p) >= threshold

    return (
        fp * (predicted & (y == 0))
        + fn * ((~predicted) & (y == 1))
    )


def clipped_neg_nll(estimator, X, y):
    """CV score using the same probability clipping rule."""

    probabilities = estimator.predict_proba(X)[:, 1]

    return -float(
        nll_per_row(y, probabilities).mean()
    )


# --------------------------------------------------
# 7. PAIRED BOOTSTRAP CONFIDENCE INTERVALS
# --------------------------------------------------

def paired_ci(difference, rng, samples=BOOTSTRAP_SAMPLES):
    """
    Bootstrap mean(calibrated loss - raw loss).
    Negative values favor calibration.
    """

    difference = np.asarray(difference)
    n = len(difference)

    estimates = np.empty(samples)

    for b in range(samples):

        indices = rng.integers(
            0, n, size=n
        )

        estimates[b] = difference[indices].mean()

    low, high = np.percentile(
        estimates, [2.5, 97.5]
    )

    return (
        float(difference.mean()),
        float(low),
        float(high)
    )


# --------------------------------------------------
# 8. SUMMARIZE MODEL RESULTS
# --------------------------------------------------

def summarize_predictions(
    name, predictions, y, rng,
    comparison_rows, metrics_rows
):

    raw = predictions["Raw"]

    for method, p in predictions.items():

        row = {
            "model": name,
            "method": method,
            "nll": float(nll_per_row(y, p).mean())
        }

        # Classification costs at all three ratios
        for fp, fn in COST_PAIRS:

            row[f"cost_{fp}_{fn}"] = float(
                cost_per_row(y, p, fp, fn).mean()
            )

        metrics_rows.append(row)

        if method == "Raw":
            continue

        # Per-observation differences
        differences = [
            (
                "NLL", "",
                nll_per_row(y, p)
                - nll_per_row(y, raw)
            )
        ]

        for fp, fn in COST_PAIRS:

            differences.append((
                "Cost",
                f"{fp}:{fn}",
                cost_per_row(y, p, fp, fn)
                - cost_per_row(y, raw, fp, fn)
            ))

        # Bootstrap each paired difference
        for metric, ratio, diff in differences:

            mean_delta, low, high = paired_ci(
                diff, rng
            )

            comparison_rows.append({
                "model": name,
                "calibration": method,
                "metric": metric,
                "cost_ratio": ratio,
                "delta_vs_raw": mean_delta,
                "ci_low": low,
                "ci_high": high
            })


# --------------------------------------------------
# 9. GENERATE COMPARISON FIGURES
# --------------------------------------------------

def plot_deltas(deltas, metric, path):

    subset = deltas[
        deltas["metric"] == metric
    ].copy()

    labels = [
        f"{row.model}: {row.calibration}"
        + (
            f" ({row.cost_ratio})"
            if metric == "Cost" else ""
        )
        for row in subset.itertuples(index=False)
    ]

    y_positions = np.arange(len(subset))

    center = subset["delta_vs_raw"].to_numpy()
    low = subset["ci_low"].to_numpy()
    high = subset["ci_high"].to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, max(3.3, 0.47 * len(labels) + 1.4))
    )

    ax.errorbar(
        center,
        y_positions,
        xerr=[center - low, high - center],
        fmt="o",
        capsize=3
    )

    ax.axvline(
        0, linestyle="--", linewidth=1
    )

    ax.set_yticks(y_positions, labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        f"Cross-fitted {metric} change "
        "(calibrated - raw); negative is better"
    )

    ax.set_title(
        f"Adult calibration: development-set {metric} "
        "differences, paired 95% bootstrap CIs"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------
# 10. MAIN ANALYSIS
# --------------------------------------------------

def main():

    # Load the existing Adult dataset
    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing {DATA}. Run 01_get_data.py first."
        )

    OUT.mkdir(exist_ok=True)

    if (OUT / "FINAL_TEST_DONE.txt").exists():
        raise RuntimeError(
            "Final test already completed. "
            "Do not refit models after test evaluation."
        )

    df = pd.read_csv(DATA)

    if "income_gt_50k" not in df.columns:
        raise ValueError(
            "Expected income_gt_50k column."
        )

    if len(df) != 48842:
        raise ValueError(
            f"Expected 48,842 rows, got {len(df)}"
        )

    y = df["income_gt_50k"].to_numpy(dtype=int)

    X = df.drop(
        columns=["income_gt_50k"]
    ).replace("?", np.nan)

    # Fingerprint the data so the test script can verify it
    dataset_sha256 = hashlib.sha256(
        DATA.read_bytes()
    ).hexdigest()

    train_idx, cal_idx, test_idx = split_indices(y)

    X_train = X.iloc[train_idx]
    y_train = y[train_idx]

    X_cal = X.iloc[cal_idx]
    y_cal = y[cal_idx]

    # We do not access test outcomes or predictions here.
    print(
        f"Adult partitions: train={len(train_idx)}, "
        f"calibration={len(cal_idx)}, "
        f"test untouched={len(test_idx)}",
        flush=True
    )

    # ----------------------------------------------
    # LOGISTIC REGRESSION
    # ----------------------------------------------

    logistic = Pipeline([
        ("preprocess", preprocessing(X_train)),
        ("model", LogisticRegression(
            C=1.0,
            max_iter=3000,
            solver="lbfgs"
        ))
    ])

    print(
        "Fitting logistic baseline with C = 1 ...",
        flush=True
    )

    logistic.fit(X_train, y_train)

    # ----------------------------------------------
    # RANDOM FOREST
    # ----------------------------------------------

    forest = Pipeline([
        ("preprocess", preprocessing(X_train)),
        ("model", RandomForestClassifier(
            n_estimators=150,
            random_state=SEED,
            n_jobs=-1
        ))
    ])

    forest_grid = {
        "model__max_depth": [8, 16, None],
        "model__min_samples_leaf": [2, 10]
    }

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    search = GridSearchCV(
        forest,
        forest_grid,
        scoring=clipped_neg_nll,
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1
    )

    print(
        "Tuning random forest with 5-fold CV "
        "(30 fits) ...",
        flush=True
    )

    search.fit(X_train, y_train)

    forest = search.best_estimator_

    fold_nll = np.array([
        -search.cv_results_[
            f"split{i}_test_score"
        ][search.best_index_]
        for i in range(CV_FOLDS)
    ])

    forest_se = (
        fold_nll.std(ddof=1) / np.sqrt(CV_FOLDS)
    )

    print(
        f"Forest best parameters: {search.best_params_}",
        flush=True
    )

    print(
        f"Forest CV NLL: {fold_nll.mean():.6f} "
        f"+/- {forest_se:.6f} (fold SE)",
        flush=True
    )

    pd.DataFrame(
        search.cv_results_
    ).to_csv(
        OUT / "forest_cv_grid.csv",
        index=False
    )

    # ----------------------------------------------
    # CROSS-FITTED CALIBRATION
    # ----------------------------------------------

    rng = np.random.default_rng(20261129)

    all_metrics = []
    all_deltas = []

    models = {}
    full_maps = {}

    for name, model in [
        ("Logistic regression", logistic),
        ("Random forest", forest)
    ]:

        print(
            f"Cross-fitting calibration: {name} ...",
            flush=True
        )

        raw, scores = model_scores(
            model, X_cal, name
        )

        predictions = cross_fit_calibrators(
            raw, scores, y_cal
        )

        summarize_predictions(
            name,
            predictions,
            y_cal,
            rng,
            all_deltas,
            all_metrics
        )

        # Fit final calibration maps on all calibration data
        # only AFTER cross-fitted development comparisons.
        full_maps[name] = {
            "Platt": fit_platt(scores, y_cal),
            "Isotonic": fit_isotonic(raw, y_cal)
        }

        models[name] = model

    # ----------------------------------------------
    # CONSTANT-DECISION BENCHMARKS
    # ----------------------------------------------

    summary = pd.DataFrame(all_metrics)
    deltas = pd.DataFrame(all_deltas)

    constant_rows = []

    prevalence = float(np.mean(y_cal))

    for fp, fn in COST_PAIRS:

        constant_rows.append({
            "cost_ratio": f"{fp}:{fn}",
            "always_below_50k_cost": fn * prevalence,
            "always_above_50k_cost": fp * (1 - prevalence)
        })

    constants = pd.DataFrame(constant_rows)

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    summary.to_csv(
        OUT / "development_crossfit_scores.csv",
        index=False
    )

    deltas.to_csv(
        OUT / "development_paired_changes.csv",
        index=False
    )

    constants.to_csv(
        OUT / "development_constant_rules.csv",
        index=False
    )

    plot_deltas(
        deltas, "NLL",
        OUT / "development_nll_changes.png"
    )

    plot_deltas(
        deltas, "Cost",
        OUT / "development_cost_changes.png"
    )

    # Save fitted classifiers and calibration maps.
    # This bundle contains no test predictions.
    bundle = {
        "dataset_sha256": dataset_sha256,
        "seed": SEED,
        "train_count": len(train_idx),
        "calibration_count": len(cal_idx),
        "test_count": len(test_idx),
        "forest_params": search.best_params_,
        "forest_cv_mean_nll": float(fold_nll.mean()),
        "forest_cv_se": float(forest_se),
        "sklearn_version": sklearn.__version__,
        "models": models,
        "calibrators": full_maps
    }

    joblib.dump(
        bundle,
        OUT / "adult_fitted_models.joblib",
        compress=3
    )

    # ----------------------------------------------
    # TEXT REPORT
    # ----------------------------------------------

    report = (
        "DEVELOPMENT EVALUATION ONLY - TEST SET UNTOUCHED\n"
        f"Dataset SHA256: {dataset_sha256}\n"
        f"Train/cal/test: {len(train_idx)}/"
        f"{len(cal_idx)}/{len(test_idx)}\n"
        "Logistic C = 1 (selected by previous 5-fold CV); "
        "previous mean CV NLL = 0.322968, "
        "fold SE = 0.002893\n"
        f"Forest best: {search.best_params_}; "
        f"mean CV NLL = {fold_nll.mean():.6f}; "
        f"fold SE = {forest_se:.6f}\n"
        "NLL clips probabilities to [1e-6, 1-1e-6].\n"
        "Calibration scores are cross-fitted with 5 folds.\n"
        "Paired bootstrap: 1000 calibration resamples "
        "(95% percentile CI).\n\n"
        "Cross-fitted scores:\n"
        + summary.round(6).to_string(index=False)
        + "\n\n"
        "Always-predict constant rules:\n"
        + constants.round(6).to_string(index=False)
        + "\n\n"
        "Paired calibrated-minus-raw differences:\n"
        + deltas.round(6).to_string(index=False)
        + "\n"
    )

    (OUT / "development_report.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report, flush=True)

    print(
        "Saved development files in results/. "
        "Do NOT run the final-test script until "
        "you have reviewed this report."
    )


if __name__ == "__main__":
    main()
