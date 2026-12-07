"""Historical PBO and RAS using the replication's predetermined strategy grid."""
from math import comb

import pandas as pd

from . import paths
from .config import load_config
from .main import run_cscv
from .overfit_statistics import compute_pbo
from .real_strategies import generate_real_strategy_returns
from .strategies import matched_strategy_grid
from .synthetic_data import simulation_dates
from ras.pbo_comparison import summarize_ras


def _historical_panel(config, n_days):
    study = config["extension"]
    dates = simulation_dates(config["n_days"])
    grid = matched_strategy_grid(dates)
    _, pnl = generate_real_strategy_returns(
        paths.WRDS_CSV, study["calibration_days"], n_days, configurations=grid,
        start_date=study["wrds_start"], end_date=study["wrds_end"])
    if not pnl.columns.equals(pd.Index(grid.strategy_id)):
        raise ValueError("Historical P&L must contain the predetermined strategy IDs in order.")
    return pnl


def run_matched_comparison():
    config = load_config()
    study = config["extension"]
    tables = paths.EXTENSION_DIR / "tables"
    estimates = pd.read_csv(tables / "ras_pbo_by_seed.csv")
    sweep = estimates.loc[estimates["seed"].isin(study["market_seeds"])]
    pnl = _historical_panel(config, config["n_days"])
    if len(pnl) != config["n_days"]:
        raise ValueError("Insufficient post-calibration sessions for the replication window.")
    rows = []
    split_tables = {}
    for blocks in study["block_counts"]:
        controls = sweep.loc[sweep["S"].eq(blocks)]
        scores = controls.pivot(index="seed", columns="scenario", values="pbo").reindex(
            index=study["market_seeds"], columns=["no_signal", "seasonal"]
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
    split_dir = tables / "sp500_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for blocks, splits in split_tables.items():
        splits.to_parquet(split_dir / f"cscv_S{blocks}.parquet", index=False)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(tables / "sp500_pbo_comparison.csv", index=False)
    print(comparison.to_string(index=False))


def run_historical_windows():
    config = load_config()
    study = config["extension"]
    blocks, horizons = config["blocks"], study["windows"]
    pnl = _historical_panel(config, None)
    if len(pnl) < horizons[-1]:
        raise ValueError(f"The configured windows need {horizons[-1]} sessions after calibration. The CSV supplies {len(pnl)}.")
    tables = paths.EXTENSION_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    calibration = study["calibration_days"]
    pd.DataFrame([dict(source_sessions=len(pnl) + calibration + 1, calibration_changes=calibration,
                       available_sessions=len(pnl), unused_trailing_sessions=len(pnl) - horizons[-1])]).to_csv(
        tables / "sp500_sample.csv", index=False)
    draws, delta, sign_seed = study["sign_draws"], study["delta"], study["sign_seed"]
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

    split_dir = tables / "sp500_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(split_tables, ignore_index=True).to_parquet(
        split_dir / f"cscv_expanding_S{blocks}.parquet", index=False
    )
    pd.DataFrame(rows, columns=[
        "T", "S", "n_strategies", "n_splits", "start_date", "end_date",
        "below_median_splits", "pbo", "median_oos_relative_rank",
    ]).to_csv(tables / "sp500_pbo_by_window.csv", index=False)
    pd.DataFrame(ras_rows).to_csv(tables / "sp500_ras_by_window.csv", index=False)
