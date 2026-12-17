
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

from statsmodels.tsa.seasonal import seasonal_decompose

# Get the location of this Python file
BASE_DIR = Path(__file__).resolve().parent

# Load datasets using the project folder location
sales = pd.read_csv(BASE_DIR / "data" / "sales.csv")
calendar = pd.read_csv(BASE_DIR / "data" / "calendar.csv")

# Convert date column
sales["week_start"] = pd.to_datetime(sales["week_start"])
calendar["week_start"] = pd.to_datetime(calendar["week_start"])

print("Sales data loaded successfully!")
print("Calendar data loaded successfully!")

print("Sales shape:", sales.shape)
print("Calendar shape:", calendar.shape)



# STEP 2: Weekly Sales Trend

# Group sales by store, department and week
weekly_sales = sales.groupby(
    ["store_id", "department", "week_start"]
)["sales_usd"].sum().reset_index()

# Create graph
plt.figure(figsize=(14, 6))

# Plot each store and department separately
for (store, department), group in weekly_sales.groupby(
    ["store_id", "department"]
):
    plt.plot(
        group["week_start"],
        group["sales_usd"],
        label=f"{store} - {department}"
    )

# Graph formatting
plt.title("Weekly Retail Sales Trends")
plt.xlabel("Week")
plt.ylabel("Sales (USD)")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

# Save graph
plt.savefig("weekly_sales_trend.png")

# Display graph
plt.show()

# STEP 3: Holiday Sales Analysis

# Merge sales with holiday information
sales_calendar = sales.merge(
    calendar[["week_start", "holiday"]],
    on="week_start",
    how="left",
    validate="many_to_one"
)

# Calculate average sales for holiday and non-holiday weeks
holiday_sales = sales_calendar.groupby(
    "holiday"
)["sales_usd"].mean()

print("\nAverage Sales: Holiday vs Non-Holiday")
print(holiday_sales)

# Create bar chart
plt.figure(figsize=(8, 5))

holiday_sales.plot(
    kind="bar",
    title="Average Sales: Holiday vs Non-Holiday",
    xlabel="Holiday",
    ylabel="Average Sales (USD)"
)

plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("holiday_sales_comparison.png")
plt.show()

# STEP 3: Holiday Sales Analysis

# Merge sales and calendar datasets
sales_calendar = sales.merge(
    calendar[["week_start", "holiday"]],
    on="week_start",
    how="left",
    validate="many_to_one"
)

# Calculate average sales
holiday_sales = sales_calendar.groupby(
    "holiday"
)["sales_usd"].mean()

print("\nHOLIDAY SALES ANALYSIS")
print(holiday_sales)

# Create comparison graph
plt.figure(figsize=(8, 5))

holiday_sales.plot(kind="bar")

plt.title("Average Sales: Holiday vs Non-Holiday")
plt.xlabel("Holiday")
plt.ylabel("Average Sales (USD)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("holiday_sales_comparison.png")
plt.show()

# STEP 4: Yearly Seasonality Analysis

# Sort sales by date
sales = sales.sort_values("week_start")

# Create output folder
import os
os.makedirs("outputs", exist_ok=True)

# Analyze each store and department separately
for (store, department), group in sales.groupby(
    ["store_id", "department"]
):

    # Set date as index
    ts = group.set_index("week_start")["sales_usd"].sort_index()

    # Ensure weekly frequency
    ts = ts.asfreq("7D")

    # Perform seasonal decomposition
    decomposition = seasonal_decompose(
        ts,
        model="additive",
        period=52,
        extrapolate_trend="freq"
    )

    # Plot decomposition
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(
        f"Seasonal Decomposition: {store} - {department}",
        fontsize=14
    )

    plt.tight_layout()

    # Save graph
    filename = f"outputs/seasonality_{store}_{department}.png"
    fig.savefig(filename)

    plt.show()

print("\nSeasonality analysis completed!")

# STEP 4: Seasonal Decomposition

import os
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Convert dates into datetime format
sales["week_start"] = pd.to_datetime(sales["week_start"])

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Analyze each store and department
for (store, department), group in sales.groupby(
    ["store_id", "department"]
):

    group = group.sort_values("week_start")

    ts = group.set_index("week_start")["sales_usd"]

    # Set weekly frequency
    ts = ts.asfreq("7D")

    if ts.isna().any():
        print(f"Missing weeks in {store} - {department}")
        continue

    # Seasonal decomposition (52 weeks)
    result = seasonal_decompose(
        ts,
        model="additive",
        period=52
    )

    # Plot results
    fig = result.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(
        f"{store} - {department} Seasonal Analysis"
    )

    plt.tight_layout()

    # Save graph
    filename = f"outputs/seasonality_{store}_{department}.png"
    fig.savefig(filename)

    plt.show()
    plt.close(fig)

print("Seasonal analysis completed successfully!")
