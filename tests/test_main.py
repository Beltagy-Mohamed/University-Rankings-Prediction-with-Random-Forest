"""One observed-score task; synthetic checks are not university results."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal


def universities(rows=40):
    return pd.DataFrame(
        {
            "Institution Name": [f"Synthetic {i}" for i in range(rows)],
            "Location": ["Example"] * rows,
            "Size": ["M"] * rows,
            "Location Full": ["Example location"] * rows,
            "2024 Rank": [str(i + 1) for i in range(rows)],
            "2025 Rank": [str(i + 5) for i in range(rows)],
            "Academic Reputation": np.linspace(10, 90, rows),
            "Employer Reputation": np.linspace(20, 80, rows),
            "Faculty Student Ratio": np.linspace(30, 70, rows),
            "Citations per Faculty": np.linspace(40, 90, rows),
            "QS Overall Score": np.linspace(25, 85, rows),
        }
    )


def test_audited_entrypoint_uses_one_overall_score_target_not_prior_year_rank():
    from main import split_features_target

    frame = universities()

    features, target = split_features_target(frame)

    assert_series_equal(target, frame["QS Overall Score"])
    assert set(features) == {
        "Academic Reputation",
        "Employer Reputation",
        "Faculty Student Ratio",
        "Citations per Faculty",
    }


def test_audited_cli_help_does_not_require_absent_data():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--data" in result.stdout
    assert "reconstruction" in result.stdout


def test_missing_and_band_targets_are_excluded_not_imputed():
    from main import split_features_target

    frame = universities().astype({"QS Overall Score": object})
    frame.loc[0, "QS Overall Score"] = np.nan
    frame.loc[1, "QS Overall Score"] = "70-75"
    before = frame.copy(deep=True)

    features, target = split_features_target(frame)

    assert len(target) == 38
    assert 0 not in target.index and 1 not in target.index
    assert list(features.index) == list(target.index)
    assert_series_equal(
        target, pd.to_numeric(frame.loc[target.index, "QS Overall Score"])
    )
    assert_frame_equal(frame, before)


def test_foreign_rank_and_name_fields_never_enter_model():
    from main import evaluate

    result = evaluate(universities())

    assert set(result["model"].feature_names_in_) == {
        "Academic Reputation",
        "Employer Reputation",
        "Faculty Student Ratio",
        "Citations per Faculty",
    }
    assert result["task"] == "same_edition_overall_score_reconstruction"
    assert set(result["metrics"]) == {"forest", "training_mean_baseline"}
    assert set(result["metrics"]["forest"]) == {"mae", "rmse", "r2", "test_rows"}


def test_training_only_imputer_and_observed_holdout_labels():
    from main import evaluate, FEATURES

    frame = universities()
    frame.loc[19, "Academic Reputation"] = 1000000
    frame.loc[0, "Employer Reputation"] = np.nan

    result = evaluate(frame)

    imputer = result["model"].named_steps["impute"]
    np.testing.assert_allclose(
        imputer.statistics_, result["X_train"][list(FEATURES)].median()
    )
    assert_series_equal(
        result["y_test"], frame.loc[result["y_test"].index, "QS Overall Score"]
    )
    assert set(result["X_train"].index).isdisjoint(result["y_test"].index)


def test_legacy_faculty_student_alias_has_one_unambiguous_mapping():
    from main import split_features_target

    frame = universities().rename(columns={"Faculty Student Ratio": "Faculty Student"})

    features, _ = split_features_target(frame)

    assert "Faculty Student Ratio" in features
    assert "Faculty Student" not in features


def test_missing_feature_schema_has_actionable_error():
    from main import split_features_target

    frame = universities().drop(columns=["Academic Reputation"])

    with pytest.raises(ValueError, match="Academic Reputation"):
        split_features_target(frame)


def test_legacy_script_delegates_to_the_same_cli():
    result = subprocess.run(
        [sys.executable, "Python Code .py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "reconstruction" in result.stdout


def test_ambiguous_faculty_aliases_are_rejected():
    from main import split_features_target

    frame = universities()
    frame["Faculty Student"] = frame["Faculty Student Ratio"]

    with pytest.raises(ValueError, match="Ambiguous"):
        split_features_target(frame)


@pytest.mark.parametrize(
    "column,value,message",
    [
        ("Academic Reputation", "bad", "numeric"),
        ("Academic Reputation", np.inf, "finite"),
        ("QS Overall Score", np.inf, "finite"),
    ],
)
def test_invalid_component_or_infinite_target_is_rejected(column, value, message):
    from main import evaluate

    frame = universities().astype({column: object})
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        evaluate(frame)


def test_insufficient_observed_targets_fail_without_imputation():
    from main import evaluate

    frame = universities()
    frame.loc[5:, "QS Overall Score"] = np.nan

    with pytest.raises(ValueError, match="10 observed"):
        evaluate(frame)


def test_cli_reports_observed_score_task_and_excluded_targets(tmp_path):
    frame = universities()
    frame.loc[0, "QS Overall Score"] = np.nan
    csv = tmp_path / "synthetic_universities.csv"
    frame.to_csv(csv, index=False)

    completed = subprocess.run(
        [sys.executable, "main.py", "--data", str(csv)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["task"] == "same_edition_overall_score_reconstruction"
    assert report["excluded_targets"] == 1
    assert "accuracy" not in completed.stdout.lower()


def test_missing_input_is_actionable_without_traceback(tmp_path):
    completed = subprocess.run(
        [sys.executable, "main.py", "--data", str(tmp_path / "absent.csv")],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 2
    assert "absent.csv" in completed.stderr
    assert "Traceback" not in completed.stderr
