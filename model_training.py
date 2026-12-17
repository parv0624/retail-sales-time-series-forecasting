
from pathlib import Path

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "outputs" / "features.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load feature dataset
df = pd.read_csv(DATA_FILE)
df["week_start"] = pd.to_datetime(df["week_start"])

print("Dataset loaded:", df.shape)

# Features used by the model
feature_columns = [
    "lag_1",
    "lag_4",
    "lag_52",
    "rolling_mean_4",
    "rolling_std_4",
    "holiday",
    "week_index",
    "store_id",
    "department"
]

target = "sales_usd"

# Remove rows where required lag features are unavailable
df = df.dropna(subset=feature_columns + [target]).copy()

# Convert categorical columns into numeric columns
X = pd.get_dummies(
    df[feature_columns],
    columns=["store_id", "department"],
    dtype=int
)

y = df[target]

# Time-based train, validation and test split
train_mask = df["split"] == "train"
val_mask = df["split"] == "validation"
test_mask = df["split"] == "test"

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[val_mask], y.loc[val_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# Train XGBoost
model = XGBRegressor(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Validation prediction
val_predictions = model.predict(X_val)

# Evaluate model
def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse

val_mae, val_rmse = evaluate(y_val, val_predictions)

print("\nXGBoost Validation Results")
print("MAE:", round(val_mae, 2))
print("RMSE:", round(val_rmse, 2))

# Refit using train + validation data
X_train_val = X.loc[train_mask | val_mask]
y_train_val = y.loc[train_mask | val_mask]

final_model = XGBRegressor(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

final_model.fit(X_train_val, y_train_val)

# Final test prediction
test_predictions = final_model.predict(X_test)

test_mae, test_rmse = evaluate(y_test, test_predictions)

print("\nXGBoost Test Results")
print("MAE:", round(test_mae, 2))
print("RMSE:", round(test_rmse, 2))

# Seasonal naive baseline comparison
test_baseline = df.loc[test_mask, "lag_52"]

baseline_mae, baseline_rmse = evaluate(y_test, test_baseline)

print("\nSeasonal Naive Test Results")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))

# Save predictions
results = df.loc[test_mask, [
    "store_id",
    "department",
    "week_start",
    "sales_usd",
    "lag_52"
]].copy()

results["xgboost_prediction"] = test_predictions
results["baseline_prediction"] = test_baseline.to_numpy()

results.to_csv(OUTPUT_DIR / "model_predictions.csv", index=False)

# Save metrics
metrics = {
    "xgboost_validation_mae": val_mae,
    "xgboost_validation_rmse": val_rmse,
    "xgboost_test_mae": test_mae,
    "xgboost_test_rmse": test_rmse,
    "baseline_test_mae": baseline_mae,
    "baseline_test_rmse": baseline_rmse
}

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "model_metrics.csv",
    index=False
)

print("\nModel training completed successfully!")
print("Predictions and metrics saved in outputs/")
