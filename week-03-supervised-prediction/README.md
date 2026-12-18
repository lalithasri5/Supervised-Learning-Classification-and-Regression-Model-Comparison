# Week 03 – Supervised Prediction Comparison

## Purpose and limitations

This beginner project demonstrates two supervised-learning task types:

- **Classification:** predict one of three wine cultivar categories from the built-in scikit-learn Wine dataset.
- **Regression:** estimate fictional delivery time in minutes from distance, traffic level and preparation time.

The data are teaching examples. The synthetic delivery records are not measurements from a real store, and the Wine dataset is not delivery data. Scores must not be interpreted as expected real-world business performance.

## Short implementation plan

- **Inputs:** scikit-learn's built-in Wine dataset and 24 generated delivery records.
- **Expected outputs:** wine class labels and numeric delivery-time estimates, plus validation metrics, held-out metrics and boundary-test results.
- **Order:** load/generate data → split → compare classifiers using 5-fold cross-validation on training data → evaluate the selected classifier on held-out data → compare regression models on one shared split → run boundary tests → save evidence.
- **Dependencies actually required:** Python 3.9+, NumPy, pandas and scikit-learn. No internet access or external dataset download is required after dependencies are installed.

## Algorithms and definitions

### Classification

- **Features:** the 13 numeric measurements supplied by `sklearn.datasets.load_wine()`.
- **Target:** wine cultivar class (three categories).
- **Models:** Logistic Regression, K-Nearest Neighbors (k=5), and RBF-kernel Support Vector Machine.
- **Preprocessing:** `StandardScaler` is inside each scikit-learn Pipeline to avoid fitting the scaler outside the cross-validation folds.
- **Validation:** 5-fold accuracy on the training portion. The model with the highest mean validation accuracy is selected, fitted on the training portion, and evaluated once on the held-out portion.

### Regression

- **Features:** `distance_km`, `traffic_level`, `preparation_minutes`.
- **Target:** generated `delivery_minutes`, a continuous numeric value.
- **Models:** DummyRegressor (mean baseline), LinearRegression, and a degree-2 PolynomialFeatures + LinearRegression pipeline.
- **Evaluation:** all models receive the same development and held-out rows. MAE, RMSE and R² are recorded. A degree 1/2/3 comparison is also saved as a controlled variation.

A regression output is numeric because delivery duration can take a range of values. A classification output is a category because the Wine target represents one of three distinct classes.

## Data provenance

- Wine data: built-in `load_wine()` dataset distributed with scikit-learn; no separate data file is downloaded.
- Delivery data: 24 fictional rows generated deterministically in the source file with NumPy seed 42. The target is created from a simple illustrative formula plus small random noise.

## Environment setup

From this folder, create and activate a virtual environment if desired.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execution order

1. Install dependencies using the commands above.
2. Run the implementation:

```bash
python src/compare_predictors.py
```

3. Read `outputs/actual_output.txt` for a readable run transcript.
4. Inspect `outputs/run_summary.json` for the full metrics and metadata.
5. Inspect the CSV files for validation scores, held-out predictions, regression comparison, polynomial-degree variation and test cases.

A successful run creates or refreshes these files:

- `outputs/classification_validation.csv`
- `outputs/classification_heldout_examples.csv`
- `outputs/regression_comparison.csv`
- `outputs/polynomial_degree_variation.csv`
- `outputs/test_report.csv`
- `outputs/run_summary.json`
- `outputs/actual_output.txt`

## Test report and boundary cases

The script executes and records:
- one valid delivery row, checking that exactly one numeric prediction is returned;
- an empty input, which must raise `ValueError`;
- a negative delivery input, which must raise `ValueError`.

The actual result and PASS/FAIL status are written to `outputs/test_report.csv`. The test statuses are computed at runtime, not assumed in advance.

## Observations to discuss

Use the generated output, not guessed values, when writing the final submission:
- compare the three classifier cross-validation scores and report the selected classifier's held-out accuracy;
- compare regression MAE/RMSE/R² against the DummyRegressor baseline;
- inspect whether changing polynomial degree improves or worsens held-out RMSE;
- note that the dataset is very small and synthetic, so the apparent relationship may be simpler than real delivery operations.

## Reproducing the Sheet 3 walkthrough

The assignment says to reproduce the exact walkthrough and supplied inputs from Sheet 3. That sheet's code/input is not included in the material provided here, so this folder implements the independent practical only. Add the Sheet 3 walkthrough as a separate source file after obtaining its exact code and sample inputs; do not invent or claim to have reproduced it.

## Repository submission

Commit this entire `week-03-supervised-prediction/` folder, including `src/`, `outputs/`, `README.md` and `requirements.txt`, to your GitHub repository. Do not commit the virtual environment folder.


## Sheet 3 walkthrough reproduction

The original Sheet 3 examples are included separately in `walkthrough/` and use the supplied built-in datasets and code logic:

- `walkthrough/lesson.py`: Iris classification and Diabetes regression test-split examples.
- `walkthrough/supervised_comparison.py`: Diabetes regression and Iris classification development cross-validation comparison.
- `walkthrough/prediction_contract.py`: deterministic linear prediction contract using `y = 2x + 5`.

Run these from the project root:

```bash
python walkthrough/lesson.py
python walkthrough/supervised_comparison.py
python walkthrough/prediction_contract.py
```

Captured outputs from the actual local runs are in `walkthrough/outputs/`. These walkthrough scripts are intentionally kept separate from the independent Wine/delivery assignment implementation in `src/compare_predictors.py`.

The walkthrough uses built-in scikit-learn datasets; no external data files are needed. The prediction-contract exercise uses a four-row NumPy array defined directly in the source. The exact prediction contract should return approximately 15 and 17 for inputs 5 and 6, respectively.
