
"""
Generate trading-strategy P&L using real S&P 500 data.

Uses the same strategy-generation functions as the
synthetic PBO experiment.
"""

import numpy as np

from .get_real_data import load_wrds_prices
from .strategies import (
    generate_strategy_configurations,
    generate_strategy_returns,
)


def generate_real_strategy_returns(
    csv_path,
    calibration_days=252,
    n_days=1000,
    n_strategies=None,
    *,
    configurations=None,
    start_date=None,
    end_date=None,
):
    """
    Apply existing trading strategies to WRDS S&P 500 prices.

    Parameters
    ----------
    csv_path : str
        Path to the locally downloaded WRDS CSV.
    calibration_days : int
        Number of daily price changes used to estimate sigma.
    n_days : int or None
        Number of observations used in the experiment.
        None uses all remaining observations.
    n_strategies : int or None
        Number of configurations selected for a small test.
        None uses the entire candidate grid.
    configurations : pandas.DataFrame, optional
        An existing strategy grid to apply in its original order. The
        default uses the entry days observed on the real trading calendar.
    """

    # Step 1: Load real prices
    prices = load_wrds_prices(
        csv_path,
        date_col="date",
        price_col="price",
    )
    prices = prices.loc[start_date:end_date]

    # Step 2: Estimate historical volatility
    if calibration_days < 2:
        raise ValueError("calibration_days must be >= 2.")

    if len(prices) <= calibration_days + 1:
        raise ValueError("Insufficient historical observations.")

    calibration_prices = prices.iloc[:calibration_days + 1]

    sigma = calibration_prices.diff().dropna().std(ddof=1)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid calibration volatility.")

    # Step 3: Separate calibration and experimental periods
    test_prices = prices.iloc[calibration_days + 1:]

    if n_days is not None:
        if n_days < 2:
            raise ValueError("n_days must be >= 2.")

        test_prices = test_prices.iloc[:n_days]

    if len(test_prices) < 2:
        raise ValueError("Insufficient experiment observations.")

    if configurations is None:
        configurations = generate_strategy_configurations(test_prices.index)

    # Step 5: Select configurations for a small integration test.
    # When n_strategies=None, the original full universe
    # is preserved without additional filtering.
    if n_strategies is not None:

        if n_strategies < 2:
            raise ValueError("n_strategies must be >= 2.")

        test_candidates = configurations.loc[
            (configurations["holding_period"] >= 2)
            & (configurations["stop_loss"] < 0)
        ]

        if n_strategies > len(test_candidates):
            raise ValueError(
                "Requested more strategies than available."
            )

        configurations = test_candidates.iloc[
            :n_strategies
        ].copy()

    # Step 6: Apply the existing strategy P&L generator
    returns = generate_strategy_returns(
        test_prices,
        configurations,
        sigma=float(sigma),
    )

    # Step 7: Display experiment information
    print("\nReal S&P 500 strategy generation")
    print("Calibration sigma:", round(float(sigma), 4))
    print("Observations:", len(test_prices))
    print("Candidate configurations:", len(configurations))
    print("Retained strategies:", returns.shape[1])
    print("P&L matrix shape:", returns.shape)

    return configurations, returns
