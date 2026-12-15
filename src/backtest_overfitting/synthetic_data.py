"""Additive Gaussian price walks with an optional monthly seasonal drift."""
from random import Random

import numpy as np
import pandas as pd


def simulation_dates(n_days=1000):
    """Return Monday-through-Thursday observation dates starting in January 2000."""
    if isinstance(n_days, (bool, np.bool_)) or not isinstance(n_days, (int, np.integer)) or n_days < 1:
        raise ValueError("n_days must be a positive integer.")
    return pd.date_range("2000-01-01", periods=n_days,
                         freq=pd.offsets.CustomBusinessDay(weekmask="Mon Tue Wed Thu"))


def random_walk(n_days=1000, initial_price=0.0, sigma=1.0, seed=42):
    """Generate a Gaussian walk with daily volatility sigma in price units."""
    simulation_dates(n_days)
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(initial_price):
        raise ValueError("sigma must be positive and finite; initial_price must be finite.")
    rng = Random(seed)
    increments = np.array([rng.gauss(0, sigma) for _ in range(n_days)])
    return initial_price + np.cumsum(increments)


def random_walk_seasonal(n_days=1000, initial_price=0.0, sigma=1.0, seed=42):
    """Add a drift of 0.25 sigma when the monthly weekday count is at most five."""
    prices = random_walk(n_days, initial_price, sigma, seed)
    dates = simulation_dates(n_days)
    starts = dates.to_numpy(dtype="datetime64[M]").astype("datetime64[D]")
    days = dates.to_numpy(dtype="datetime64[D]")
    # The authors count Fridays toward the drift window even though prices skip Fridays.
    business_day = 1 + np.maximum(0, np.busday_count(starts + np.timedelta64(1, "D"), days))
    shift = np.where(business_day <= 5, .25 * sigma, 0.)
    return prices + np.cumsum(shift)
