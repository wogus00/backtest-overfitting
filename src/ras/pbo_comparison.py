"""Compare PBO and RAS on matched strategy panels."""
import numpy as np

from backtest_overfitting.cscv import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from ras.core import ras_sharpe


def prepare_pbo_data_for_ras(returns):
    """Scale each rule's P&L by its full-calendar sample standard deviation.

    RAS counts inactive days as zero. CSCV still needs the original gaps.
    """
    calendar_pnl = returns.fillna(0.0)

    volatility = calendar_pnl.std(axis=0, ddof=1)

    if not np.isfinite(volatility).all() or (volatility <= 0).any():
        raise ValueError("Invalid strategy volatility")

    X = calendar_pnl.div(volatility, axis=1).to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("RAS input contains non-finite values")

    return X


def summarize_ras(returns, B, delta, sign_seed):
    """Summarize the search adjustment on a panel of eligible strategies."""
    X = prepare_pbo_data_for_ras(returns)
    result = ras_sharpe(X, B=B, delta=delta, seed=sign_seed)
    bounds = result["lower_bound"]
    return {
        "complexity": result["rademacher_complexity"],
        "haircut": result["haircut"],
        "best_empirical_sharpe": float(result["empirical_sharpe"].max()),
        "best_adjusted_bound": float(bounds.max()),
        "positive_bounds": int((bounds > 0).sum()),
    }


def compare_pbo_and_ras(returns, block_counts, B=1000, delta=0.1, sign_seed=42):
    """Score each CSCV universe using PBO and full-sample RAS on the same dates."""
    rows = []
    ras_by_universe = {}
    for blocks in block_counts:
        splits = run_cscv(returns, S=blocks)
        eligibility = splits.attrs["eligibility"]
        columns = tuple(eligibility.loc[eligibility["eligible"], "column_index"])
        # Block counts can change CSCV eligibility. RAS only depends on the panel.
        if columns not in ras_by_universe:
            eligible_pnl = returns.iloc[:, list(columns)]
            ras_by_universe[columns] = summarize_ras(eligible_pnl, B, delta, sign_seed)
        rows.append({
            "T": len(returns),
            "S": blocks,
            "n_splits": len(splits),
            "n_strategies": len(columns),
            "pbo": compute_pbo(splits),
            **ras_by_universe[columns],
        })
    return rows
