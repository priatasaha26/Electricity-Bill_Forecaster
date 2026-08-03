"""
Electricity Bill Forecaster
============================
Predicts monthly electricity consumption (units) and bill amount using
Multiple Linear Regression, based on historical usage data.

Usage:
    python bill_forecaster.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt


DATA_PATH = "data/electricity_usage.csv"
FEATURES = [
    "month_of_year",
    "avg_temp_celsius",
    "household_size",
    "appliance_count",
    "ac_usage_hours",
    "prior_month_units",
]
TARGET_UNITS = "units_consumed"
TARGET_BILL = "bill_amount"


def load_data(path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} monthly records from {path}")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic statistics and check for missing values."""
    print("\n--- Data Overview ---")
    print(df.describe())
    print("\nMissing values per column:")
    print(df.isnull().sum())


def train_model(df: pd.DataFrame, target: str):
    """Split the data and train a multiple linear regression model."""
    X = df[FEATURES]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test, label: str):
    """Print evaluation metrics and feature coefficients."""
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n--- {label} Model Performance (held-out test data) ---")
    print(f"Mean Absolute Error : {mae:.2f}")
    print(f"RMSE                : {rmse:.2f}")
    print(f"R^2 Score           : {r2:.3f}")

    print(f"\n--- {label} Feature Coefficients ---")
    for feature, coef in zip(FEATURES, model.coef_):
        print(f"{feature:<20}: {coef:+.3f}")
    print(f"{'Intercept':<20}: {model.intercept_:+.3f}")

    return y_pred


def plot_predictions(y_test, y_pred, title, out_path):
    """Save a scatter plot comparing actual vs predicted values."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel(f"Actual {title}")
    plt.ylabel(f"Predicted {title}")
    plt.title(f"Actual vs Predicted {title}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")


def forecast_next_month(units_model, bill_model, month_of_year, avg_temp,
                         household_size, appliance_count, ac_usage_hours,
                         prior_month_units):
    """Forecast next month's units consumed and bill amount for given inputs."""
    new_data = pd.DataFrame(
        [[month_of_year, avg_temp, household_size, appliance_count,
          ac_usage_hours, prior_month_units]],
        columns=FEATURES,
    )
    predicted_units = float(units_model.predict(new_data)[0])
    predicted_bill = float(bill_model.predict(new_data)[0])
    return predicted_units, predicted_bill


def main():
    df = load_data(DATA_PATH)
    explore_data(df)

    # Model 1: predict units consumed
    units_model, _, X_test_u, _, y_test_u = train_model(df, TARGET_UNITS)
    y_pred_u = evaluate_model(units_model, X_test_u, y_test_u, "Units Consumed")
    plot_predictions(y_test_u, y_pred_u, "Units Consumed", "units_predictions_plot.png")

    # Model 2: predict bill amount
    bill_model, _, X_test_b, _, y_test_b = train_model(df, TARGET_BILL)
    y_pred_b = evaluate_model(bill_model, X_test_b, y_test_b, "Bill Amount")
    plot_predictions(y_test_b, y_pred_b, "Bill Amount", "bill_predictions_plot.png")

    # Example forecast for a new month
    units, bill = forecast_next_month(
        units_model, bill_model,
        month_of_year=7, avg_temp=33.5, household_size=4,
        appliance_count=9, ac_usage_hours=8.5, prior_month_units=380,
    )
    print(f"\nExample forecast -> Units: {units:.1f} kWh | Bill: {bill:.2f}")


if __name__ == "__main__":
    main()
