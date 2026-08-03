# Electricity Bill Forecaster

Predicts monthly electricity consumption (in units/kWh) and the resulting bill
amount using **Multiple Linear Regression**, based on historical household
usage data.

## Tech Stack
- Python 3
- Pandas — data loading and manipulation
- NumPy — numerical operations
- scikit-learn — multiple linear regression, train/test split, metrics
- Matplotlib — visualization

## Project Structure
```
electricity-bill-forecaster/
├── data/
│   └── electricity_usage.csv   # Sample dataset (240 monthly records)
├── bill_forecaster.py           # Main script: load, train, evaluate, forecast
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset
`data/electricity_usage.csv` contains 240 monthly household records with:

| Column               | Description                                         |
|----------------------|------------------------------------------------------|
| month_index           | Sequential month counter                             |
| month_of_year         | Calendar month (1–12), captures seasonality          |
| avg_temp_celsius      | Average monthly temperature                          |
| household_size        | Number of people in the household                    |
| appliance_count       | Number of major appliances in regular use             |
| ac_usage_hours        | Average daily air conditioner usage (hours)          |
| prior_month_units     | Units consumed in the previous month                 |
| units_consumed        | Target 1 — total units consumed that month (kWh)     |
| bill_amount           | Target 2 — final bill amount for that month           |

This is synthetic data generated to reflect realistic seasonal and
household-driven electricity usage patterns. To use your own data, replace
`data/electricity_usage.csv` with the same column structure (or update
`FEATURES`/targets in `bill_forecaster.py`).

## How It Works
1. **Load data** — reads the CSV into a Pandas DataFrame.
2. **Explore data** — prints summary statistics and checks for missing values.
3. **Train/test split** — 80/20 split using scikit-learn.
4. **Train two models** — one Multiple Linear Regression model predicts
   `units_consumed`, a second predicts `bill_amount` directly, both using the
   same six input features.
5. **Evaluate** — reports MAE, RMSE, and R² for each model on the held-out
   test set, plus each feature's coefficient (its effect on the prediction).
6. **Visualize** — saves scatter plots of actual vs. predicted values for
   both units consumed and bill amount.
7. **Forecast** — shows an example prediction for a new/upcoming month given
   its expected temperature, household size, appliance count, AC hours, and
   prior month's usage.

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/electricity-bill-forecaster.git
cd electricity-bill-forecaster

# 2. (Optional but recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the forecaster
python bill_forecaster.py
```

## Sample Output
```
--- Units Consumed Model Performance (held-out test data) ---
Mean Absolute Error : 16.94
RMSE                : 20.73
R^2 Score           : 0.951

--- Bill Amount Model Performance (held-out test data) ---
Mean Absolute Error : 121.95
RMSE                : 149.23
R^2 Score           : 0.951

Example forecast -> Units: 559.8 kWh | Bill: 4105.38
```

## Possible Extensions
- Add a time-series model (e.g. ARIMA or Prophet) to compare against the
  regression approach, since usage has a clear seasonal/monthly pattern.
- Try Ridge or Lasso regression to reduce sensitivity to correlated features
  (e.g. AC hours and temperature).
- Add real utility tariff slabs (tiered pricing) instead of a flat rate per
  unit, for a more realistic bill calculation.
- Build a simple web form where a user enters next month's expected
  conditions and gets an instant forecast.

## License
MIT
