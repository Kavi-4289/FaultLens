
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD SAVED MODEL AND PREPROCESSORS
# ==========================================

model_dir = Path("models")

model = joblib.load(
    model_dir / "faultlens_rf_model.pkl"
)

imputer = joblib.load(
    model_dir / "faultlens_imputer.pkl"
)

scaler = joblib.load(
    model_dir / "faultlens_scaler.pkl"
)

feature_columns = joblib.load(
    model_dir / "faultlens_feature_names.pkl"
)

print("Model files loaded successfully!")
print("Model:", type(model).__name__)
print("Expected features:", len(feature_columns))


# ==========================================
# 2. LOAD ORIGINAL HELD-OUT TEST DATA
# ==========================================

holdout_path = (
    model_dir / "faultlens_holdout_test.pkl"
)

holdout = joblib.load(holdout_path)

X_test = holdout["X_test"]
y_test = holdout["y_test"]

print("\nHeld-out test data loaded!")
print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)


# ==========================================
# 3. CHECK FEATURE COLUMNS
# ==========================================

if not isinstance(X_test, pd.DataFrame):
    X_test = pd.DataFrame(
        X_test,
        columns=feature_columns
    )

X_test.columns = X_test.columns.astype(str).str.strip()

missing_features = [
    col for col in feature_columns
    if col not in X_test.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )

# Arrange features in the exact training order
X_test = X_test[feature_columns].copy()

if len(X_test) != len(y_test):
    raise ValueError(
        "Test features and labels have different row counts."
    )


# ==========================================
# 4. CLEAN TEST FEATURES
# ==========================================

X_test = X_test.apply(
    pd.to_numeric,
    errors="coerce"
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

y_actual = pd.Series(y_test).reset_index(drop=True)


# ==========================================
# 5. APPLY SAVED PREPROCESSORS
# ==========================================

print("\nApplying saved imputer and scaler...")

X_imputed = imputer.transform(X_test)

X_scaled = scaler.transform(X_imputed)


# ==========================================
# 6. PREDICT USING RANDOM FOREST
# ==========================================

print("Predicting held-out test records...")

y_predicted = model.predict(X_scaled)

y_predicted = pd.Series(y_predicted).reset_index(drop=True)


# ==========================================
# 7. CALCULATE EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(
    y_actual,
    y_predicted
)

correct = (y_actual == y_predicted).sum()
incorrect = len(y_actual) - correct


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("FAULTLENS - HELD-OUT MODEL EVALUATION")
print("==========================================")

print("Total Test Records:", len(y_actual))
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print(f"Accuracy: {accuracy * 100:.4f}%")

print("\nCLASSIFICATION REPORT")
print("------------------------------------------")

print(
    classification_report(
        y_actual,
        y_predicted,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

print("\nCONFUSION MATRIX")
print("------------------------------------------")

class_labels = sorted(
    set(y_actual) | set(y_predicted)
)

cm = confusion_matrix(
    y_actual,
    y_predicted,
    labels=class_labels
)

cm_df = pd.DataFrame(
    cm,
    index=class_labels,
    columns=class_labels
)

print(cm_df)


# ==========================================
# 10. SAVE HELD-OUT PREDICTIONS
# ==========================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

results = pd.DataFrame({
    "Actual Label": y_actual,
    "Predicted Label": y_predicted
})

results["Prediction Result"] = np.where(
    results["Actual Label"] == results["Predicted Label"],
    "Correct",
    "Incorrect"
)

output_path = (
    output_dir / "faultlens_holdout_results.csv"
)

results.to_csv(
    output_path,
    index=False
)

print("\nResults saved to:", output_path)
print("\nHELD-OUT EVALUATION COMPLETED!")

print("\nFEATURE COLUMN VERIFICATION")

print("Total model features:", len(feature_columns))

print(
    "Matching columns:",
    [
        col for col in feature_columns
        if "Fwd Header Length" in col
    ]
)
# ==========================================
# 11. COMPARE DASHBOARD MODEL
# ==========================================

dashboard_model = joblib.load(
    model_dir / "faultlens_rf_model.pkl"
)

dashboard_imputer = joblib.load(
    model_dir / "faultlens_imputer.pkl"
)

dashboard_scaler = joblib.load(
    model_dir / "faultlens_scaler.pkl"
)

dashboard_features = joblib.load(
    model_dir / "faultlens_feature_names.pkl"
)

print("\nDASHBOARD MODEL COMPARISON")

print("Dashboard model:", type(dashboard_model).__name__)

print("Dashboard features:", len(dashboard_features))

print(
    "Feature lists identical:",
    list(feature_columns) == list(dashboard_features)
)

X_dashboard = holdout["X_test"].copy()

if not isinstance(X_dashboard, pd.DataFrame):
    X_dashboard = pd.DataFrame(
        X_dashboard,
        columns=feature_columns
    )

X_dashboard.columns = X_dashboard.columns.astype(str).str.strip()

X_dashboard = X_dashboard[dashboard_features]

X_dashboard = X_dashboard.apply(
    pd.to_numeric,
    errors="coerce"
)

X_dashboard = X_dashboard.replace(
    [np.inf, -np.inf],
    np.nan
)

X_dashboard = dashboard_imputer.transform(X_dashboard)
X_dashboard = dashboard_scaler.transform(X_dashboard)

dashboard_predictions = dashboard_model.predict(X_dashboard)

dashboard_accuracy = accuracy_score(
    y_actual,
    dashboard_predictions
)

print(
    f"Dashboard model accuracy: {dashboard_accuracy * 100:.4f}%"
)

print(
    "Predictions identical:",
    np.array_equal(
        y_predicted.to_numpy(),
        dashboard_predictions
    )
)