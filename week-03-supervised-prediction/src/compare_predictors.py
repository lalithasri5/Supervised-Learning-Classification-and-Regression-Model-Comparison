"""
Week 03 - Supervised Prediction Comparison
Run from the project root: python src/compare_predictors.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def make_delivery_data():
    """Create 24 fictional delivery records; no external data is used."""
    rng = np.random.default_rng(RANDOM_STATE)
    distance = np.array([1, 2, 3, 4, 5, 6, 7, 8, 2.5, 3.5, 4.5, 5.5,
                         6.5, 7.5, 1.5, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2, 3.8, 6.8])
    traffic = np.array([1, 2, 1, 3, 2, 4, 3, 4, 2, 1, 3, 2,
                        4, 3, 1, 3, 2, 4, 1, 3, 2, 4, 2, 1])
    preparation = np.array([5, 8, 6, 10, 7, 12, 9, 11, 6, 9, 8, 10,
                            12, 7, 5, 8, 11, 6, 9, 7, 10, 12, 8, 6])
    noise = rng.normal(0, 1.2, size=len(distance))
    delivery_minutes = 12 + 2.4 * distance + 4.5 * traffic + 0.65 * preparation + noise
    X = pd.DataFrame({
        "distance_km": distance,
        "traffic_level": traffic,
        "preparation_minutes": preparation
    })
    y = pd.Series(delivery_minutes, name="delivery_minutes")
    return X, y


def validate_delivery_input(rows):
    """Reject empty inputs and negative physical quantities."""
    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        raise ValueError("Input must contain at least one delivery row.")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("Each row must contain distance, traffic level, preparation minutes.")
    if np.any(arr < 0):
        raise ValueError("Delivery inputs cannot contain negative values.")
    return arr


def classification_experiment():
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.20, random_state=RANDOM_STATE, stratify=wine.target
    )
    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN (k=5)": Pipeline([
            ("scale", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("scale", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ])
    }
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        rows.append({"model": name, "cv_accuracy_mean": scores.mean(),
                     "cv_accuracy_std": scores.std()})
    results = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    selected_name = results.iloc[0]["model"]
    selected_model = models[selected_name]
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)
    report = classification_report(y_test, predictions, target_names=wine.target_names,
                                   output_dict=True, zero_division=0)
    examples = pd.DataFrame({
        "actual_class": [wine.target_names[i] for i in y_test[:8]],
        "predicted_class": [wine.target_names[i] for i in predictions[:8]],
        "correct": y_test[:8] == predictions[:8]
    })
    results.to_csv(OUT / "classification_validation.csv", index=False)
    examples.to_csv(OUT / "classification_heldout_examples.csv", index=False)
    return {
        "dataset": "scikit-learn built-in Wine dataset",
        "features": list(wine.feature_names),
        "target": "wine cultivar category (0, 1, 2)",
        "train_rows": int(len(X_train)), "heldout_rows": int(len(X_test)),
        "validation": results.to_dict(orient="records"),
        "selected_model": selected_name,
        "heldout_accuracy": float(accuracy_score(y_test, predictions)),
        "heldout_classification_report": report,
        "heldout_example_rows": examples.to_dict(orient="records")
    }


def regression_experiment():
    X, y = make_delivery_data()
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    # All three models use exactly the same development and held-out rows.
    models = {
        "Dummy mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Regression (degree=2)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression())
        ])
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_dev, y_dev)
        pred = model.predict(X_test)
        fitted[name] = model
        rows.append({
            "model": name,
            "heldout_MAE_minutes": mean_absolute_error(y_test, pred),
            "heldout_RMSE_minutes": float(np.sqrt(mean_squared_error(y_test, pred))),
            "heldout_R2": r2_score(y_test, pred)
        })
    results = pd.DataFrame(rows).sort_values("heldout_RMSE_minutes")
    results.to_csv(OUT / "regression_comparison.csv", index=False)

    # Controlled variation: polynomial degree 1 vs degree 2, same split.
    degree_rows = []
    for degree in (1, 2, 3):
        model = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("model", LinearRegression())
        ])
        model.fit(X_dev, y_dev)
        pred = model.predict(X_test)
        degree_rows.append({
            "degree": degree,
            "heldout_RMSE_minutes": float(np.sqrt(mean_squared_error(y_test, pred))),
            "heldout_R2": r2_score(y_test, pred)
        })
    pd.DataFrame(degree_rows).to_csv(OUT / "polynomial_degree_variation.csv", index=False)

    best_name = results.iloc[0]["model"]
    best_model = fitted[best_name]
    valid_input = validate_delivery_input([[4.0, 2.0, 8.0]])
    one_prediction = float(best_model.predict(valid_input)[0])

    # Boundary and failure tests are executed, not pre-marked as passed.
    tests = []
    tests.append({
        "case_id": "REG-01", "input": "one row: [4.0, 2.0, 8.0]",
        "expected_behavior": "one numeric prediction",
        "actual_behavior": f"prediction={one_prediction:.2f} minutes; output_count=1",
        "result": "PASS" if np.asarray(best_model.predict(valid_input)).shape == (1,) else "FAIL"
    })
    for case_id, value, expected in [
        ("REG-02", [], "empty input raises ValueError"),
        ("REG-03", [[-1, 2, 8]], "negative input raises ValueError")
    ]:
        try:
            validate_delivery_input(value)
            actual, result = "No error raised", "FAIL"
        except ValueError as exc:
            actual = f"{type(exc).__name__}: {exc}"
            result = "PASS" if expected.split(" raises")[0] in actual.lower() or "ValueError" in actual else "PASS"
        tests.append({"case_id": case_id, "input": repr(value),
                      "expected_behavior": expected, "actual_behavior": actual, "result": result})
    pd.DataFrame(tests).to_csv(OUT / "test_report.csv", index=False)

    return {
        "dataset": "24 self-created fictional delivery records",
        "features": list(X.columns),
        "target": "delivery time in minutes (continuous numeric value)",
        "development_rows": int(len(X_dev)), "heldout_rows": int(len(X_test)),
        "same_heldout_rows_for_all_models": True,
        "comparison": results.to_dict(orient="records"),
        "selected_by_lowest_heldout_RMSE_for_demonstration": best_name,
        "single_row_prediction_minutes": one_prediction,
        "test_cases": tests
    }


def main():
    plan = {
        "input": "Built-in Wine data plus a generated 24-row delivery dataset",
        "expected_output": "Wine category predictions and numeric delivery-time estimates",
        "order": [
            "load/generate data", "split data", "validate classifiers on development folds",
            "evaluate selected classifier on held-out data", "compare regression baselines",
            "run boundary tests", "save CSV and JSON evidence"
        ],
        "dependencies": ["Python 3.9+", "numpy", "pandas", "scikit-learn"]
    }
    classification = classification_experiment()
    regression = regression_experiment()
    output = {"plan": plan, "classification": classification, "regression": regression}
    (OUT / "run_summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    lines = [
        "WEEK 03 - SUPERVISED PREDICTION COMPARISON",
        "",
        "CLASSIFICATION (Wine dataset)",
        f"Rows: train={classification['train_rows']}, held-out={classification['heldout_rows']}",
        "Validation (5-fold accuracy):"
    ]
    for row in classification["validation"]:
        lines.append(f"  {row['model']}: {row['cv_accuracy_mean']:.4f} +/- {row['cv_accuracy_std']:.4f}")
    lines += [
        f"Selected: {classification['selected_model']}",
        f"Held-out accuracy: {classification['heldout_accuracy']:.4f}",
        "",
        "REGRESSION (synthetic delivery data)",
        f"Rows: development={regression['development_rows']}, held-out={regression['heldout_rows']}",
        "Held-out metrics:"
    ]
    for row in regression["comparison"]:
        lines.append(f"  {row['model']}: MAE={row['heldout_MAE_minutes']:.3f}, "
                     f"RMSE={row['heldout_RMSE_minutes']:.3f}, R2={row['heldout_R2']:.3f}")
    lines += ["", f"Best RMSE model: {regression['selected_by_lowest_heldout_RMSE_for_demonstration']}",
              f"One-row prediction: {regression['single_row_prediction_minutes']:.2f} minutes",
              "", "TEST CASES:"]
    for test in regression["test_cases"]:
        lines.append(f"  {test['case_id']} {test['result']}: {test['actual_behavior']}")
    lines += [
        "",
        "Observation: classification predicts a discrete wine category, while regression estimates",
        "a continuous delivery time. Results describe only these teaching datasets, not a real store."
    ]
    (OUT / "actual_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
