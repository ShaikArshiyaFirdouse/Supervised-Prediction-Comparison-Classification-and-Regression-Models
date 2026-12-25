# Week 03 – Supervised Prediction Comparison

**Project Title:** Supervised Prediction Comparison: Classification and Regression Models

## Project Summary
This practical compares supervised machine-learning models on classification and regression tasks using Python and scikit-learn. For classification, the built-in Wine dataset is used to compare Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM) models with feature scaling inside pipelines. A training/validation split selects the model, which is then evaluated on held-out test examples. For regression, the built-in Diabetes dataset is used to compare a Dummy Regressor baseline, Linear Regression, and a Polynomial Regression pipeline using the same development/test split.

The project reports actual model metrics, predictions, and observations, while documenting dataset provenance, limitations, and basic edge-case checks. Results are educational and should not be interpreted as evidence of real-world deployment performance.

## Key Deliverables
- Wine classification comparison: Logistic Regression, KNN, and SVM
- Validation-based model selection and held-out test evaluation
- Scaling applied inside classification pipelines to avoid leakage
- Diabetes regression comparison: Dummy, Linear, and Polynomial models
- Regression metrics and example predictions
- Saved output tables in `outputs/`
- README with execution steps, dataset provenance, observations, and limitations

## Folder Structure
```text
week03_supervised_prediction_comparison/
├── README.md
├── requirements.txt
├── run_project.py
├── src/
│   └── model_comparison.py
└── outputs/
    ├── classification_results.csv
    ├── classification_test_predictions.csv
    ├── regression_results.csv
    ├── regression_test_predictions.csv
    └── run_summary.txt
```

## Requirements
- Python 3.9+
- scikit-learn
- pandas
- numpy

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run the Project
From the project folder:
```bash
python run_project.py
```
The script creates or refreshes the CSV reports and run summary in `outputs/`.

## Dataset Provenance
- **Wine classification:** built-in Wine recognition dataset distributed with scikit-learn (`sklearn.datasets.load_wine`). It contains numeric chemical-analysis features and three wine classes.
- **Regression:** built-in Diabetes dataset distributed with scikit-learn (`sklearn.datasets.load_diabetes`). The target is a quantitative disease-progression measure.
- No external dataset download or private data is required.

## Methodology
### Classification
1. Split the Wine dataset into training, validation, and test subsets with stratification.
2. Compare Logistic Regression, KNN, and SVM using pipelines with `StandardScaler`.
3. Select the model with the highest validation accuracy.
4. Refit the selected pipeline on the combined training and validation data.
5. Report held-out test accuracy, classification report, confusion matrix, and example predictions.

### Regression
1. Split the Diabetes dataset into development and test sets.
2. Compare a `DummyRegressor` baseline, `LinearRegression`, and a pipeline with polynomial feature expansion plus linear regression.
3. Use the same split for every model.
4. Report test MAE, RMSE, and R², plus sample predictions.

## Output Files
- `classification_results.csv`: validation scores and final test score for classifiers.
- `classification_test_predictions.csv`: actual and predicted class for selected held-out rows.
- `regression_results.csv`: test MAE, RMSE, and R² for each regressor.
- `regression_test_predictions.csv`: actual and predicted numeric target values.
- `run_summary.txt`: concise observations and dataset/model notes.

## Observations and Limitations
- Scaling is important for distance- and margin-based classifiers such as KNN and SVM; putting it inside a pipeline keeps preprocessing fit to the training data.
- Validation accuracy is used for model selection, while the test set is reserved for final reporting.
- Polynomial regression can capture nonlinear patterns but may overfit; test metrics, not training fit alone, are used to assess it.
- Results depend on the fixed random seed, split, and hyperparameters. This small educational comparison is not an exhaustive search.
- The Diabetes target is a numeric measure, so regression predicts a number. Wine classification predicts one of three category labels.
- These experiments do not establish performance on unrelated production data.

## Edge-Case / Basic Checks
The script includes lightweight checks for empty feature arrays and single-row prediction input, and confirms the generated prediction arrays have the expected length. These checks do not replace full production validation.

## Project Context
Week 03 practical assignment for a supervised prediction comparison. The code is independently runnable and documents the built-in datasets and configuration used.
