# University metrics — overall-score reconstruction

An educational Random Forest exercise with **one canonical task**: reconstruct observed `QS Overall Score` from four same-edition component metrics. It is neither future university-rank forecasting nor a model of changes in institutional quality. Component scores may directly contribute to the published overall score, so fit quality is not independent ranking validity.

## Input contract and provenance

No dataset is committed. The earlier exploratory script referenced a local file named `qs-world-rankings-2025.csv`; no verified snapshot, acquisition method/permission or dataset license accompanies it. Obtain permitted data yourself and record source/version, edition, permission and SHA-256 with every reported run. The code does not infer an edition from a filename or establish data ownership.

Use a headered CSV with these finite numeric fields:

| Column | Role |
| --- | --- |
| `QS Overall Score` | Observed target, in input score points |
| `Academic Reputation` | Same-edition component feature |
| `Employer Reputation` | Same-edition component feature |
| `Faculty Student Ratio` | Same-edition component feature |
| `Citations per Faculty` | Same-edition component feature |

The older spelling `Faculty Student` is accepted as an alias **only when** `Faculty Student Ratio` is absent. Both together are ambiguous and rejected. Other missing required columns produce named errors. Blank component features are allowed and median-imputed inside training folds; nonnumeric/infinite features fail. An all-empty training feature uses the explicit zero fallback, not an observed score.

Missing, nonnumeric or banded overall-score labels are **excluded with a reported count**, never mean/median-imputed or converted from a range to an invented point. Infinite labels fail. At least 10 observed numeric targets are required. Neither `2024 Rank` nor `2025 Rank`, institution names, locations or size are model inputs. Rank strings/ranges are ignored, not silently treated as point ranks. Keep one edition and one row per institution; confirm this externally because the supplied data's provenance is unavailable.

## Run (Python 3.11)

From this repository root in an isolated virtual environment:

```powershell
python -m pip install -r Requirements.txt -r requirements-dev.txt
python main.py --help
python main.py --data path/to/university_rankings.csv
python -m pytest -q
python -m ruff check main.py "Python Code .py" tests
```

`Requirements.txt` retains its original capital R; commands and CI use that exact filename on case-sensitive systems too. `main.py` is the canonical implementation; the historical `Python Code .py` filename delegates to the exact same CLI (including `--help`) and contains no independent target or undefined `rf` search.

## Evaluation and result provenance

A fixed seed-42 80/20 random holdout evaluates same-edition reconstruction, **not temporal forecasting**. A small three-fold training-only GridSearchCV selects among two forest depths (100 trees, one worker). Median feature imputation is inside the CV pipeline. The untouched held-out observed labels are evaluated once and compared to a training-mean baseline.

CLI JSON names the task, selected parameters, training CV R², excluded-target count, MAE/RMSE in input score points, R² as a fraction and holdout size. R² is not percentage-correct accuracy. Single-split results require uncertainty/sensitivity analysis and independent data before generalization claims.

**No original-data training was rerun.** The unsupported 87% accuracy/R², MSE 16.83 and old best-parameter claims have been withdrawn rather than replaced with invented results. Tests train only on deterministic synthetic data; they establish pipeline behavior, not university prediction quality. No stored model pickle is loaded or distributed. CI runs the same module used by both entry points.

No repository license file was supplied; verify code and data permissions separately before reuse.
