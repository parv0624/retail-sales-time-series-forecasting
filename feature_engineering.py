
import pandas as pd
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load datasets
sales = pd.read_csv(BASE_DIR / "data" / "sales.csv")
calendar = pd.read_csv(BASE_DIR / "data" / "calendar.csv")

print("Sales data loaded successfully!")
print("Calendar data loaded successfully!")

# Convert date column
sales["week_start"] = pd.to_datetime(sales["week_start"])
calendar["week_start"] = pd.to_datetime(calendar["week_start"])

# Merge sales and calendar data
df = sales.merge(
    calendar,
    on="week_start",
    how="left",
    validate="many_to_one"
)

# Sort data separately for each store and department
df = df.sort_values(
    ["store_id", "department", "week_start"]
).reset_index(drop=True)

# Group sales by store and department
groups = df.groupby(["store_id", "department"])["sales_usd"]

# Create lag features
df["lag_1"] = groups.shift(1)
df["lag_4"] = groups.shift(4)
df["lag_52"] = groups.shift(52)

# Create rolling features using past sales only
df["rolling_mean_4"] = groups.transform(
    lambda s: s.shift(1).rolling(4).mean()
)

df["rolling_std_4"] = groups.transform(
    lambda s: s.shift(1).rolling(4).std()
)

# Create output folder
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

# Save engineered dataset
output_file = output_dir / "features.csv"
df.to_csv(output_file, index=False)

# Display results
print("\nFeature engineering completed!")

print("\nDataset shape:", df.shape)

print("\nNew features:")
print(df[[
    "lag_1",
    "lag_4",
    "lag_52",
    "rolling_mean_4",
    "rolling_std_4"
]].head(10))

print("\nMissing values in new features:")
print(df[[
    "lag_1",
    "lag_4",
    "lag_52",
    "rolling_mean_4",
    "rolling_std_4"
]].isnull().sum())

print("\nSaved file:", output_file)
