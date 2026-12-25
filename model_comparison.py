"""Week 03 supervised classification and regression model comparison."""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RANDOM_STATE = 42


def compare_classifiers():
    data = load_wine()
    X, y = data.data, data.target
    if X.size == 0 or len(y) == 0:
        raise ValueError("Classification dataset is empty.")

    # First reserve a test set; split the remaining development data for validation.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=y_dev
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ]),
    }

    validation = {}
    rows = []
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        score = accuracy_score(y_val, pred)
        validation[name] = score
        rows.append({"model": name, "validation_accuracy": score})

    selected_name = max(validation, key=validation.get)
    selected = models[selected_name]
    selected.fit(X_dev, y_dev)
    test_pred = selected.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)

    for row in rows:
        row["selected_model"] = selected_name
        row["heldout_test_accuracy"] = test_acc if row["model"] == selected_name else np.nan

    pd.DataFrame(rows).to_csv(OUT / "classification_results.csv", index=False)
    sample_count = min(12, len(y_test))
    pd.DataFrame({
        "sample_index": np.arange(sample_count),
        "actual_class": y_test[:sample_count],
        "predicted_class": test_pred[:sample_count],
        "correct": y_test[:sample_count] == test_pred[:sample_count]
    }).to_csv(OUT / "classification_test_predictions.csv", index=False)

    report = classification_report(y_test, test_pred, target_names=data.target_names)
    matrix = confusion_matrix(y_test, test_pred)
    return {
        "selected": selected_name,
        "validation": validation,
        "test_accuracy": test_acc,
        "report": report,
        "confusion": matrix.tolist(),
        "sample_count": sample_count,
        "class_names": list(data.target_names)
    }


def compare_regressors():
    data = load_diabetes()
    X, y = data.data, data.target
    if X.size == 0 or len(y) == 0:
        raise ValueError("Regression dataset is empty.")

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models = {
        "Dummy Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Polynomial Regression (degree=2)": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression())
        ]),
    }

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_dev, y_dev)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "model": name,
            "test_MAE": mean_absolute_error(y_test, pred),
            "test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "test_R2": r2_score(y_test, pred)
        })

    pd.DataFrame(rows).to_csv(OUT / "regression_results.csv", index=False)
    best_name = min(rows, key=lambda row: row["test_RMSE"])["model"]
    best_pred = predictions[best_name]
    sample_count = min(12, len(y_test))
    pd.DataFrame({
        "sample_index": np.arange(sample_count),
        "actual_target": y_test[:sample_count],
        "predicted_target": best_pred[:sample_count],
        "model_used": best_name
    }).to_csv(OUT / "regression_test_predictions.csv", index=False)

    return rows, best_name, sample_count


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cls = compare_classifiers()
    reg_rows, best_reg, reg_samples = compare_regressors()

    summary = [
        "WEEK 03 — SUPERVISED PREDICTION COMPARISON",
        "",
        "Classification dataset: scikit-learn Wine recognition dataset",
        f"Validation scores: {cls['validation']}",
        f"Selected classifier: {cls['selected']}",
        f"Held-out test accuracy: {cls['test_accuracy']:.4f}",
        f"Test examples saved: {cls['sample_count']}",
        "",
        "Classification report on held-out test set:",
        cls["report"],
        f"Confusion matrix: {cls['confusion']}",
        "",
        "Regression dataset: scikit-learn Diabetes dataset",
        "Regression results (same development/test split):",
    ]
    for row in reg_rows:
        summary.append(
            f"- {row['model']}: MAE={row['test_MAE']:.3f}, "
            f"RMSE={row['test_RMSE']:.3f}, R2={row['test_R2']:.3f}"
        )
    summary += [
        f"Lowest test RMSE model: {best_reg}",
        f"Regression example predictions saved: {reg_samples}",
        "",
        "Observation: classification outputs class categories, while regression outputs "
        "a continuous numeric estimate. Scaling is performed within pipelines for "
        "classification and the linear regression pipeline. Scores are specific to "
        "these built-in datasets, random split, and model settings."
    ]
    (OUT / "run_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nReports saved to: {OUT}")


if __name__ == "__main__":
    main()
