# Data dictionary
CSV headers and representative values are shown below. IDs are join keys, not predictive features. Numeric zeros are observed zero, not missing data. Dates are ISO format; currency is fictional USD. Multi-value fields use |.

## sales
- `store_id`: e.g. `S1`
- `department`: e.g. `food`
- `week_start`: e.g. `2022-01-03`
- `sales_usd`: e.g. `943.28`

## calendar
- `week_start`: e.g. `2022-01-03`
- `week_index`: e.g. `0`
- `holiday`: e.g. `0`
- `split`: e.g. `train`

See README for target, units, split and leakage rules.
