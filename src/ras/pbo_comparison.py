
import numpy as np
import pandas as pd

from backtest_overfitting import paths
from backtest_overfitting.main import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from ras.core import ras_sharpe


def prepare_pbo_data_for_ras(returns):
    """
    Convert the saved PBO strategy P&L matrix into
    volatility-normalized observations for RAS.

    Exploratory convention:
    - Unrecorded P&L is treated as zero.
    - Volatility is calculated over the full calendar.
    - The original return matrix is not modified.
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


def run_ras_on_pbo_data(
    experiment="demo_experiment",
    seed=42,
    B=1000,
    delta=0.1,
    n_strategies=None,
):
    """
    Run the existing RAS implementation on saved
    PBO simulation data.
    """
    returns_dir = paths.processed_dir(experiment, seed) / "returns"

    results = {}

    for scenario in ("no_signal", "seasonal"):
        returns = pd.read_parquet(
            returns_dir / f"{scenario}.parquet"
        )

        if n_strategies is not None:
            returns = returns.iloc[:, :n_strategies]

        results[scenario] = {
            "strategies": returns.shape[1],
            "observations": len(returns),
            **summarize_ras(returns, B, delta, seed),
        }

    return pd.DataFrame.from_dict(results, orient="index")

if __name__ == "__main__":
    results = run_ras_on_pbo_data(
        experiment="demo_experiment",
        seed=42,
        B=1000,
        delta=0.1,
    )

    print("\nRAS Results Using PBO Simulated Data")
    print(results.to_string())
    
# To run this script, you can use the following code:
#
# from ras.pbo_comparison import run_ras_on_pbo_data
#
# results = run_ras_on_pbo_data(
#     experiment="demo_experiment",
#     seed=42,
#     B=1000,
#     delta=0.1,
# )
#
# print(results.to_string())
