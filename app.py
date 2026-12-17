
from pathlib import Path
import pandas as pd
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Page configuration
st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Retail Sales Forecasting Dashboard")
st.write(
    "Analyze historical retail sales and compare "
    "actual sales with machine learning predictions."
)

# Load data
@st.cache_data
def load_data():
    predictions = pd.read_csv(
        OUTPUT_DIR / "model_predictions.csv"
    )

    metrics = pd.read_csv(
        OUTPUT_DIR / "model_metrics.csv"
    )

    predictions["week_start"] = pd.to_datetime(
        predictions["week_start"]
    )

    return predictions, metrics


try:
    df, metrics = load_data()

    # Model performance
    st.header("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "XGBoost Test MAE",
        f"${metrics.iloc[0]['xgboost_test_mae']:.2f}"
    )

    col2.metric(
        "XGBoost Test RMSE",
        f"${metrics.iloc[0]['xgboost_test_rmse']:.2f}"
    )

    improvement = (
        1 - metrics.iloc[0]["xgboost_test_mae"]
        / metrics.iloc[0]["baseline_test_mae"]
    ) * 100

    col3.metric(
        "Improvement over Baseline",
        f"{improvement:.2f}%"
    )

    st.divider()

    # Filters
    st.header("Sales Prediction Analysis")

    col1, col2 = st.columns(2)

    stores = sorted(df["store_id"].unique())

    selected_store = col1.selectbox(
        "Select Store",
        stores
    )

    departments = sorted(
        df.loc[
            df["store_id"] == selected_store,
            "department"
        ].unique()
    )

    selected_department = col2.selectbox(
        "Select Department",
        departments
    )

    # Filter data
    filtered = df[
        (df["store_id"] == selected_store)
        & (df["department"] == selected_department)
    ].sort_values("week_start")

    # Sales chart
    st.subheader("Actual vs Predicted Sales")

    chart_data = filtered.set_index("week_start")[
        [
            "sales_usd",
            "xgboost_prediction",
            "baseline_prediction"
        ]
    ].rename(columns={
        "sales_usd": "Actual Sales",
        "xgboost_prediction": "XGBoost Prediction",
        "baseline_prediction": "Seasonal Naive"
    })

    st.line_chart(chart_data)

    # Prediction table
    st.subheader("Prediction Details")

    display_data = filtered[
        [
            "week_start",
            "sales_usd",
            "xgboost_prediction",
            "baseline_prediction"
        ]
    ].copy()

    display_data.columns = [
        "Week",
        "Actual Sales",
        "XGBoost Prediction",
        "Baseline Prediction"
    ]

    st.dataframe(
        display_data,
        use_container_width=True
    )

    # Download predictions
    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Predictions CSV",
        data=csv,
        file_name="retail_sales_predictions.csv",
        mime="text/csv"
    )

    st.success("Dashboard loaded successfully!")

except FileNotFoundError:
    st.error(
        "Required output files not found. "
        "Run model_training.py first."
    )
