"""Same-edition overall-score reconstruction, not future university-rank forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

FEATURES = (
    "Academic Reputation",
    "Employer Reputation",
    "Faculty Student Ratio",
    "Citations per Faculty",
)
TARGET = "QS Overall Score"


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select same-edition components and observed numeric overall-score labels.

    Unknown/banded labels are excluded, never imputed; malformed features and
    ambiguous aliases raise ValueError. Names and rank-year columns never enter X.
    """
    if "Faculty Student" in frame and "Faculty Student Ratio" in frame:
        raise ValueError("Ambiguous Faculty Student / Faculty Student Ratio columns")
    renamed = frame.rename(columns={"Faculty Student": "Faculty Student Ratio"})
    missing = sorted(set([*FEATURES, TARGET]) - set(renamed.columns))
    if missing:
        raise ValueError(f"Missing university columns: {', '.join(missing)}")
    target = pd.to_numeric(renamed[TARGET], errors="coerce")
    if np.isinf(target.to_numpy(dtype=float)).any():
        raise ValueError("QS Overall Score labels must be finite")
    observed = target.notna()
    try:
        features = renamed.loc[observed, list(FEATURES)].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as error:
        raise ValueError(
            "University component features must be numeric or blank"
        ) from error
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("University component features must be finite or blank")
    return features.copy(), target.loc[observed].copy()


def train_model(features: pd.DataFrame, target: pd.Series) -> GridSearchCV:
    """Select a bounded forest depth using training-fold-only median imputation."""
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "forest",
                RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
            ),
        ]
    )
    search = GridSearchCV(
        pipeline,
        {"forest__max_depth": [None, 10]},
        scoring="r2",
        cv=KFold(3, shuffle=True, random_state=42),
        n_jobs=1,
        error_score="raise",
    )
    search.fit(features, target)
    return search


def regression_metrics(
    observed: pd.Series, predicted: np.ndarray
) -> dict[str, float | int]:
    """Report input-score-point MAE/RMSE and dimensionless R², never accuracy."""
    return {
        "mae": float(mean_absolute_error(observed, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "r2": float(r2_score(observed, predicted)),
        "test_rows": len(observed),
    }


def evaluate(frame: pd.DataFrame) -> dict[str, object]:
    """Evaluate one selected forest and training-mean baseline on observed labels."""
    features, target = split_features_target(frame)
    if len(target) < 10:
        raise ValueError("Need at least 10 observed numeric QS Overall Score labels")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    search = train_model(X_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(X_test)
    baseline = np.full(len(y_test), y_train.mean())
    return {
        "task": "same_edition_overall_score_reconstruction",
        "model": model,
        "search": search,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "excluded_targets": len(frame) - len(target),
        "metrics": {
            "forest": regression_metrics(y_test, predictions),
            "training_mean_baseline": regression_metrics(y_test, baseline),
        },
    }


def main() -> None:
    """Read a permitted local CSV and emit traceable task/CV/holdout metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Local one-edition CSV; see README schema",
    )
    args = parser.parse_args()
    try:
        result = evaluate(pd.read_csv(args.data))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    search = result["search"]
    summary = {key: result[key] for key in ("task", "excluded_targets", "metrics")}
    summary.update(
        selected_parameters=search.best_params_,
        training_cv_r2=float(search.best_score_),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
