"""Compare WRDS S&P 500 PBO with the replication's 20 simulated markets per scenario."""
from math import comb

import pandas as pd

from backtest_overfitting import paths
from backtest_overfitting.cscv import DEFAULT_BLOCKS
from backtest_overfitting.main import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from backtest_overfitting.real_strategies import generate_real_strategy_returns
from backtest_overfitting.strategies import generate_strategy_configurations, generate_strategy_returns
from backtest_overfitting.synthetic_data import random_walk, simulation_dates


def main():
    report_dir = paths.ROOT / "report"
    estimates = pd.read_csv(report_dir / "ras_pbo_by_seed.csv")
    sweep = estimates.loc[estimates["seed"].between(0, 19)]
    dates = simulation_dates(1000)
    grid = generate_strategy_configurations(dates)
    source = paths.DATA_DIR / "raw" / "sp500" / "sp500_wrds.csv"
    _, pnl = generate_real_strategy_returns(source, n_days=len(dates), configurations=grid)

    # Check column order as well as size: the first column wins a training tie.
    reference = generate_strategy_returns(pd.Series(random_walk(len(dates), seed=0), index=dates), grid)
    if pnl.shape != reference.shape or not pnl.dtypes.equals(reference.dtypes):
        raise ValueError("Real and synthetic P&L must have the same shape, ordered IDs and dtypes.")

    rows = []
    split_tables = {}
    for blocks in (4, 8, DEFAULT_BLOCKS):
        controls = sweep.loc[sweep["S"].eq(blocks)]
        scores = controls.pivot(index="seed", columns="scenario", values="pbo").reindex(
            index=range(20), columns=["no_signal", "seasonal"]
        )
        n_splits = comb(blocks, blocks // 2)
        if (scores.isna().any().any() or not controls["T"].eq(len(pnl)).all()
                or not controls["n_splits"].eq(n_splits).all()
                or not controls["n_strategies"].eq(pnl.shape[1]).all()):
            raise ValueError(f"Incomplete or incompatible simulated benchmarks for S={blocks}.")

        splits = run_cscv(pnl, S=blocks)
        if len(splits) != n_splits or not splits.attrs["eligibility"]["eligible"].all():
            raise ValueError(f"The real splits or eligible universe differ from the controls at S={blocks}.")
        below_median = splits["relative_rank"] < 0.5
        if below_median.ne(splits["logit"] < 0).any():
            raise ValueError("The held-out ranks and PBO logits disagree.")
        row = {
            "S": blocks, "T": len(pnl), "n_strategies": pnl.shape[1], "n_splits": n_splits,
            "sp500_start": pnl.index[0].date(), "sp500_end": pnl.index[-1].date(),
            "sp500_below_median_splits": int(below_median.sum()), "sp500_pbo": compute_pbo(splits),
            "n_simulations_per_scenario": len(scores),
        }
        for scenario, values in scores.items():
            row[f"{scenario}_mean_pbo"] = values.mean()
            row[f"{scenario}_min_pbo"] = values.min()
            row[f"{scenario}_max_pbo"] = values.max()
        rows.append(row)
        splits.attrs.clear()
        split_tables[blocks] = splits

    panel_dir = paths.DATA_DIR / "processed" / "sp500" / "returns"
    panel_dir.mkdir(parents=True, exist_ok=True)
    pnl.to_parquet(panel_dir / "sp500.parquet")
    split_dir = paths.RESULT_DIR / "sp500" / "matched"
    split_dir.mkdir(parents=True, exist_ok=True)
    for blocks, splits in split_tables.items():
        splits.to_parquet(split_dir / f"cscv_S{blocks}.parquet", index=False)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(report_dir / "sp500_pbo_comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
