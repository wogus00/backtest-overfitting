"""Apply the replication's trading rules to historical S&P 500 prices."""

import numpy as np

from .get_real_data import load_wrds_prices
from .strategies import generate_strategy_returns


def generate_real_strategy_returns(
    csv_path,
    calibration_days=252,
    n_days=1000,
    *,
    configurations,
    start_date=None,
    end_date=None,
):
    """Calibrate stops before the evaluation window and preserve the supplied grid.

    Use all remaining sessions when n_days is None.
    """
    prices = load_wrds_prices(csv_path, date_col="date", price_col="price")
    prices = prices.loc[start_date:end_date]

    if calibration_days < 2:
        raise ValueError("calibration_days must be >= 2.")
    if len(prices) <= calibration_days + 1:
        raise ValueError("Insufficient historical observations.")

    calibration_prices = prices.iloc[:calibration_days + 1]
    sigma = calibration_prices.diff().dropna().std(ddof=1)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid calibration volatility.")

    test_prices = prices.iloc[calibration_days + 1:]
    if n_days is not None:
        if n_days < 2:
            raise ValueError("n_days must be >= 2.")
        test_prices = test_prices.iloc[:n_days]
    if len(test_prices) < 2:
        raise ValueError("Insufficient experiment observations.")

    returns = generate_strategy_returns(test_prices, configurations, sigma=float(sigma))

    print("\nReal S&P 500 strategy generation")
    print("Calibration sigma:", round(float(sigma), 4))
    print("Observations:", len(test_prices))
    print("Candidate configurations:", len(configurations))
    print("Retained strategies:", returns.shape[1])
    print("P&L matrix shape:", returns.shape)

    return configurations, returns
