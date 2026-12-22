# Space Mission Success Prediction

Machine learning classification project predicting space mission outcomes.

## Overview
Random Forest classifier (Scikit-Learn) trained on historical space mission data to
predict whether a mission succeeds or fails.

## Approach
- Exploratory analysis with Pandas and Seaborn (`Pictures/` — launch trends, success
  rates by year/company/country, distributions)
- Feature engineering on mission, vehicle, and company attributes
- Model comparison: Logistic Regression vs Random Forest
  (`Pictures/confusion_matrix_*.png`, `roc_curves_models.png`,
  `model_comparison_metrics.png`, `feature_importance_random_forest.png`)
- Hyperparameter tuning with k-fold cross-validation

## Architecture
```mermaid
flowchart LR
    A[Datasets/modeling_dataset.csv] --> B[src/pipeline.py<br/>load and median-fill]
    B --> C[Stratified 80/20 split]
    C --> D[Logistic Regression]
    C --> E[Random Forest]
    D --> F[evaluate: accuracy,<br/>precision, recall, F1]
    E --> F
    F --> G[examples/run_pipeline_demo.py]
    H[tests/ + GitHub Actions CI] -.guards.-> B
    I[Codes/ notebook + Pictures/] -.EDA and tuning.-> A
```

## Results
- **Random Forest accuracy: 87%** after tuning
- Full report: `Report/Space Mission Success Prediction.pdf`

## Project structure
```
├── Codes/      # Space_Mission_Success_Prediction.ipynb
├── Datasets/   # original, cleaned, and modeling datasets (CSV)
├── Pictures/   # EDA charts, confusion matrices, ROC curves, feature importance
├── Report/     # written report (.pdf + .docx)
├── examples/   # runnable demo of the training pipeline
├── src/        # reusable training pipeline
└── tests/      # pytest unit tests for the pipeline
```

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Codes/Space_Mission_Success_Prediction.ipynb
```

## Tests and CI
The reusable training pipeline in `src/pipeline.py` is covered by pytest
unit tests in `tests/` (23 tests: synthetic data mirroring the modeling CSV
schema, plus contract tests pinning the committed dataset's shape, target
balance, missing values, and encoded categories). GitHub Actions (`.github/workflows/ci.yml`) byte-compiles the sources
and runs the test suite on every push and pull request to `main`:

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Examples
`examples/run_pipeline_demo.py` runs the reusable pipeline on the real
modeling dataset and prints a model comparison, the best model's confusion
matrix, and the random forest's feature importances:

```bash
python examples/run_pipeline_demo.py
```

On the committed dataset (4,324 missions, 1957-2020, 89.7% success rate)
it reports logistic regression F1 0.9458 vs random forest F1 0.9410; the
random forest ranks `year` (0.52) and `loc_city` (0.24) as the most
important features.

## Make shortcuts
The `Makefile` wraps the common commands (`PY` is overridable):

```bash
make setup   # pip install -r requirements.txt
make test    # python -m pytest -q
make demo    # python examples/run_pipeline_demo.py
make clean   # remove caches and bytecode
```

## FAQ / troubleshooting

**Why does logistic regression report 89.7% accuracy but catch no failures?**
On the demo's test split it predicts success for every mission, so its
accuracy and precision both equal the 89.7% success rate and its recall is
1.0, while the confusion matrix shows all 89 failures missed. That is the
class-imbalance trap in this dataset: with 3,879 successes against 445
failures, a model can look accurate without learning to spot failures. The
random forest scores slightly lower on accuracy (89.1%) but does flag some
failures (22 of the 89 in the test split), which is the more useful signal
if the goal is warning about risky missions.

**Why do the demo numbers differ from the 87% in Results?**
The demo runs the reusable pipeline exactly as written in `src/pipeline.py`:
a default random forest on one stratified 80/20 split with seed 42. The
notebook's tuning flow is a different evaluation setup, so the two numbers
are not measured the same way.

**Why are 126 years missing, and what happens to them?**
Those rows in `Datasets/modeling_dataset.csv` have no launch year recorded.
`prepare_features` fills missing numeric values with the column median
before training, since scikit-learn models do not accept NaN inputs. The
contract tests in `tests/test_dataset.py` pin the count at 126 so a changed
dataset cannot slip in unnoticed.

**The company and location columns are just numbers. Is that right?**
Yes: they are label-encoded category codes (for example 56 company codes,
0 to 55), not quantities. A tree model can split on them either way, but
logistic regression treats the codes as ordered numbers, which is one
reason its results here should be read with care. One-hot encoding would be
the cleaner treatment for a linear model.

**Where do I run the demo from?**
Anywhere: `examples/run_pipeline_demo.py` resolves the dataset path from
its own location. The pipeline functions themselves default to the
repo-relative `Datasets/modeling_dataset.csv`, so call them from the repo
root or pass an explicit path.
