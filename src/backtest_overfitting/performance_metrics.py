"""Annualized Sharpe and zero-target Sortino ratios for price-unit P&L."""
import numpy as np
import pandas as pd


METRICS = ("sharpe", "sortino")


def validate_metric(metric):
    if metric not in METRICS:
        raise ValueError(f"Expected a metric in {METRICS}, got {metric!r}.")


def calendar_day_weights(dates):
    """Count days until the next observation and give the last row one day.

    Compute weights before splitting so a gap between selected blocks
    doesn't add the skipped days to the annualization period.
    """
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("Expected a DatetimeIndex.")
    if (len(dates) == 0 or dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing):
        raise ValueError("Expected nonempty, unique, increasing dates.")
    days = dates.to_numpy(dtype="datetime64[D]")
    weights = np.r_[np.diff(days).astype(float), 1.]
    if np.any(weights <= 0):
        raise ValueError("Expected at most one observation per calendar day.")
    return weights


def pnl_moments(pnl, metric):
    """Count, mean, and squared deviations per rule, also used for CSCV blocks."""
    validate_metric(metric)
    values = np.asfortranarray(pnl, dtype=float)
    if values.ndim != 2 or np.isinf(values).any():
        raise ValueError("Expected a 2D P&L matrix containing finite values or NaN.")
    count = np.sum(~np.isnan(values), axis=0)
    mean = np.divide(np.nansum(values, axis=0), count,
                     out=np.zeros(values.shape[1]), where=count > 0)
    deviations = values - mean if metric == "sharpe" else np.minimum(values, 0.)
    return count, mean, np.nansum(deviations**2, axis=0)


def annualized_ratios(count, mean, squared, calendar_days):
    """Use all recorded observations in the denominator, including entry zeros."""
    if not np.isfinite(calendar_days) or calendar_days <= 0:
        raise ValueError("calendar_days must be finite and positive.")
    mean_square = np.divide(squared, count, out=np.zeros_like(mean), where=count > 0)
    scores = np.divide(mean, np.sqrt(mean_square), out=np.full_like(mean, np.nan),
                       where=(count > 2) & (mean_square > 0))
    return scores * np.sqrt(count * 365.25 / calendar_days)


def column_pnl_ratios(pnl, calendar_days, metric):
    return annualized_ratios(*pnl_moments(pnl, metric), calendar_days)


def column_pnl_sharpe_ratios(pnl, calendar_days):
    return column_pnl_ratios(pnl, calendar_days, "sharpe")


def column_pnl_sortino_ratios(pnl, calendar_days):
    return column_pnl_ratios(pnl, calendar_days, "sortino")


def _pnl_ratio(pnl, start_date, end_date, metric):
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if pd.isna(start) or pd.isna(end) or end < start:
        raise ValueError("Expected valid experiment dates with start <= end.")
    values = pd.Series(pnl, dtype=float).to_numpy()[:, None]
    return float(column_pnl_ratios(values, (end - start).days + 1, metric)[0])


def pnl_sharpe_ratio(pnl, start_date, end_date):
    return _pnl_ratio(pnl, start_date, end_date, "sharpe")


def pnl_sortino_ratio(pnl, start_date, end_date):
    """Annualized mean P&L divided by downside deviation from zero."""
    return _pnl_ratio(pnl, start_date, end_date, "sortino")


def evaluate_pnl_strategies(strategy_matrix, metric="sharpe"):
    """Full-sample ratios for date-aligned price-unit P&L (NaN = unrecorded)."""
    if not isinstance(strategy_matrix, pd.DataFrame):
        raise TypeError("strategy_matrix must be a Pandas DataFrame.")
    dates = strategy_matrix.index
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError("P&L must have a DatetimeIndex for calendar annualization.")
    if (len(dates) == 0 or dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing):
        raise ValueError("P&L must have nonempty, unique, increasing dates.")
    if strategy_matrix.columns.hasnans or not strategy_matrix.columns.is_unique:
        raise ValueError("Strategy IDs must be nonmissing and unique.")
    days = (dates[-1] - dates[0]).days + 1
    scores = column_pnl_ratios(strategy_matrix.to_numpy(dtype=float), days, metric)
    return pd.DataFrame({"strategy_id": strategy_matrix.columns, metric: scores})
