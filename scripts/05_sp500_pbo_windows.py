"""Measure PBO and RAS on the same expanding S&P 500 trading windows."""
from math import comb

import pandas as pd

from backtest_overfitting import paths
from backtest_overfitting.cscv import DEFAULT_BLOCKS
from backtest_overfitting.main import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from backtest_overfitting.real_strategies import generate_real_strategy_returns
from backtest_overfitting.strategies import generate_strategy_configurations
from backtest_overfitting.synthetic_data import simulation_dates
from ras.pbo_comparison import summarize_ras


def main():
    blocks = DEFAULT_BLOCKS
    grid = generate_strategy_configurations(simulation_dates(1000))
    source = paths.DATA_DIR / "raw" / "sp500" / "sp500_wrds.csv"
    _, pnl = generate_real_strategy_returns(source, n_days=None, configurations=grid)
    longest = len(pnl) // blocks * blocks
    if longest < 1000:
        raise ValueError("The baseline needs 1,000 trading sessions after calibration.")
    horizons = sorted({t for t in (1000, 2000, 4000, longest) if t <= longest})

    draws, delta, sign_seed = 1000, 0.1, 42
    rows, ras_rows, split_tables = [], [], []
    for size in horizons:
        window = pnl.iloc[:size]
        splits = run_cscv(window, S=blocks)
        if len(splits) != comb(blocks, blocks // 2) or not splits.attrs["eligibility"]["eligible"].all():
            raise ValueError(f"CSCV split count or strategy universe changed at T={size}.")
        below_median = splits["relative_rank"].lt(0.5)
        pbo = compute_pbo(splits)
        if below_median.ne(splits["logit"].lt(0)).any() or below_median.mean() != pbo:
            raise ValueError(f"Held-out ranks disagree with PBO at T={size}.")
        sample = {
            "T": size, "n_strategies": window.shape[1],
            "start_date": window.index[0].date(), "end_date": window.index[-1].date(),
        }
        rows.append({
            **sample, "S": blocks, "n_splits": len(splits),
            "below_median_splits": int(below_median.sum()), "pbo": pbo,
            "median_oos_relative_rank": splits["relative_rank"].median(),
        })
        ras_rows.append({
            **sample, "sign_draws": draws, "delta": delta, "sign_seed": sign_seed,
            **summarize_ras(window, B=draws, delta=delta, sign_seed=sign_seed),
        })
        splits.attrs.clear()
        split_tables.append(splits.assign(T=size))
        print(f"{size} sessions through {window.index[-1].date()}: {pbo:.2%} PBO", flush=True)

    split_dir = paths.RESULT_DIR / "sp500" / "matched"
    split_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(split_tables, ignore_index=True).to_parquet(
        split_dir / f"cscv_expanding_S{blocks}.parquet", index=False
    )
    report = paths.ROOT / "report"
    pd.DataFrame(rows, columns=[
        "T", "S", "n_strategies", "n_splits", "start_date", "end_date",
        "below_median_splits", "pbo", "median_oos_relative_rank",
    ]).to_csv(report / "sp500_pbo_by_window.csv", index=False)
    pd.DataFrame(ras_rows).to_csv(report / "sp500_ras_by_window.csv", index=False)


if __name__ == "__main__":
    main()
