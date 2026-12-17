# Retail Sales Time-Series Forecasting

## Compact scope
624 weekly observations: two stores x two departments x 156 weeks. Calendar flags and chronological splits are supplied. Target is next week's sales_usd. There are no real Walmart records or future economic indicators.

## Tasks
1. Audit one row per store/department/week. Plot each series and decompose with a 52-week seasonal period. You have three cycles total, so keep SARIMA orders small and discuss instability.
2. Construct lags 1/4/52 and rolling mean/std after shifting sales by one week, separately per series.
3. Compare supplied lag-52 baseline with SARIMA and XGBoost or sklearn gradient boosting. Fit feature transforms and model selection only on past observations.
4. Walk forward one week at a time. The baseline uses observed sales from 52 weeks ago. For a four-week fixed-origin forecast, do not use actual future lag-1/rolling values: recurse through predictions or train direct horizon models.
5. Report MAE/RMSE by series and split, actual-versus-predicted plots, and a four-week forecast. Seasonal-naive predictions may beat complex models on a small sample.

## Splits
Weeks 0-119 train, 120-139 validation, 140-155 test. Use calendar.csv to join split by week_start. Model/tune on train/validation then test once. For lag-52 models the earliest 52 rows per series are unavailable. Calendar holidays are known ahead. Do not randomly split time series or pool lags across stores. Monetary units are fictional USD. Cloud deployment is optional.
## Dataset substitution
This pack uses original synthetic teaching data instead of the named external dataset in the project brief. It supports a compact learning exercise, not the original dataset's scale or empirical claims. Optional model packages may require internet to install. No model weights or real user records are bundled.


## Setup and submission
Extract the ZIP. Python 3.10+ is sufficient for `python baseline.py`, which produces predictions and evaluation metrics locally. Starter code is intentionally a baseline: complete the modeling and analysis tasks yourself. Optional packages: `python -m pip install -r requirements.txt`. Submit runnable code/notebook, prediction CSV, validation/test metrics and a short error analysis. No cloud account, paid API or instructor files are needed.

All records are synthetic educational examples. The compact data supports baseline exercises, not production validation, claimed ROI or large-model training. Original data/code/text are released under CC0 1.0; dependencies retain their own licenses.
