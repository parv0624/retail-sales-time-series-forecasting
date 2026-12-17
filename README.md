# 📊 Retail Sales Time-Series Forecasting

An end-to-end Machine Learning project that analyzes historical retail sales data and predicts future sales using Time-Series Analysis and XGBoost.

**Live Dashboard:** [Open Retail Sales Forecasting Dashboard](https://retail-sales-time-series-forecasting-6hyjupmey9facfkamdznzy.streamlit.app/)

**GitHub Repository:** [Retail Sales Time-Series Forecasting](https://github.com/parv0624/retail-sales-time-series-forecasting)

---

## 🚀 Project Overview

Retail businesses need accurate sales forecasts to manage inventory, plan resources, and make better business decisions.

This project uses historical weekly retail sales data to build a forecasting model. It compares an XGBoost machine learning model against a Seasonal Naive baseline and presents the results through an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze historical retail sales patterns.
- Identify trends, seasonality, and holiday effects.
- Perform time-series feature engineering.
- Train and evaluate an XGBoost forecasting model.
- Compare model performance with a Seasonal Naive baseline.
- Visualize actual and predicted sales.
- Build and deploy an interactive dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Statsmodels | Time-series analysis |
| Scikit-learn | Model evaluation |
| XGBoost | Machine learning model |
| Streamlit | Interactive dashboard |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
retail-sales-time-series-forecasting/
│
├── data/
│   ├── sales.csv
│   └── calendar.csv
│
├── outputs/
│   ├── model_predictions.csv
│   ├── overall_model_comparison.png
│   ├── holiday_sales_comparison.png
│   └── metrics.json
│
├── app.py
├── eda.py
├── baseline.py
├── feature_engineering.py
├── model_training.py
├── model_visualization.py
│
├── requirements.txt
├── DATA_DICTIONARY.md
└── README.md
```

## 📈 Dataset Information

The project uses a synthetic educational retail dataset.

- 624 weekly sales observations.
- 2 stores.
- 2 departments per store.
- 156 weeks of historical data.
- Calendar information including holiday indicators.

**Note:** The dataset is synthetic and does not represent actual Walmart or other retailer records.

## ⚙️ Project Workflow

1. **Exploratory Data Analysis (EDA):** Examine sales trends, missing values, duplicates, and seasonal patterns.
2. **Feature Engineering:** Create lag features and rolling statistics for weekly sales.
3. **Model Training:** Train an XGBoost forecasting model.
4. **Model Evaluation:** Compare XGBoost with a Seasonal Naive baseline using MAE and RMSE.
5. **Visualization:** Plot actual versus predicted sales.
6. **Dashboard Deployment:** Present model results through Streamlit.

## 🧠 Machine Learning Model

The main forecasting model is **XGBoost Regressor**.

Important features include:

- Lag 1: Previous week's sales.
- Lag 4: Sales from four weeks earlier.
- Lag 52: Sales from the same week in the previous yearly cycle.
- Rolling Mean: Average sales over recent weeks.
- Rolling Standard Deviation: Variation in recent sales.
- Holiday indicator: Calendar-based holiday information.

## 🏆 Model Performance

The model was evaluated on a chronological test set.

| Metric | XGBoost | Seasonal Naive |
|---|---:|---:|
| Test MAE | $67.32 | $109.55 |
| Test RMSE | $81.69 | $125.28 |

**Result:** XGBoost achieved approximately **38.55% lower MAE** than the Seasonal Naive baseline on the test set.

Lower MAE and RMSE indicate more accurate predictions.

## 📊 Dashboard Features

The Streamlit dashboard provides:

- Model performance metrics.
- Actual vs predicted sales comparison.
- Store selection.
- Department selection.
- Prediction details in tabular format.
- Downloadable prediction CSV.

## 💻 How to Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/parv0624/retail-sales-time-series-forecasting.git
```

### 2. Open the project folder

```bash
cd retail-sales-time-series-forecasting
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## 📌 Project Results

This project demonstrates how time-series analysis and machine learning can be used to forecast retail sales.

The XGBoost model performed better than the Seasonal Naive baseline on the test dataset, demonstrating the value of combining historical sales patterns with engineered features.

## 🔮 Future Improvements

- Experiment with SARIMA and other forecasting models.
- Add longer-horizon forecasting.
- Include additional business and economic variables.
- Improve model tuning and validation.
- Add more interactive dashboard features.

## 👨‍💻 Author

**Parv Saini**

GitHub: [@parv0624](https://github.com/parv0624)

---

⭐ If you find this project interesting, feel free to explore the repository and the live dashboard.