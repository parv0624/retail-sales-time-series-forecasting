
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Load test predictions
df = pd.read_csv(OUTPUT_DIR / "model_predictions.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

# Plot actual vs predicted for each store and department
for (store, department), group in df.groupby(
    ["store_id", "department"]
):
    group = group.sort_values("week_start")

    plt.figure(figsize=(12, 5))

    plt.plot(
        group["week_start"],
        group["sales_usd"],
        label="Actual Sales",
        marker="o"
    )

    plt.plot(
        group["week_start"],
        group["xgboost_prediction"],
        label="XGBoost Prediction",
        marker="o"
    )

    plt.plot(
        group["week_start"],
        group["baseline_prediction"],
        label="Seasonal Naive Baseline",
        linestyle="--"
    )

    plt.title(f"Actual vs Predicted Sales - {store} {department}")
    plt.xlabel("Week")
    plt.ylabel("Sales (USD)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = f"comparison_{store}_{department}.png"
    plt.savefig(OUTPUT_DIR / filename)
    plt.close()

# Overall actual vs predicted
plt.figure(figsize=(12, 6))

plt.plot(
    df["sales_usd"].values,
    label="Actual Sales",
    marker="o"
)

plt.plot(
    df["xgboost_prediction"].values,
    label="XGBoost Prediction",
    marker="o"
)

plt.title("Overall Actual vs XGBoost Predictions")
plt.xlabel("Test Observation")
plt.ylabel("Sales (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "overall_model_comparison.png")
plt.close()

print("Visualization completed!")
print("Graphs saved in outputs folder.")
