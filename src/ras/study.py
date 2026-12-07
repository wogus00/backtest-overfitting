"""Matched PBO and RAS experiments on the paper's two simulated markets."""
import pandas as pd

from backtest_overfitting import paths
from backtest_overfitting.config import load_config
from backtest_overfitting.cscv import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from backtest_overfitting.sensitivity import save_sensitivity
from backtest_overfitting.strategies import generate_strategy_returns, matched_strategy_grid
from backtest_overfitting.synthetic_data import random_walk, random_walk_seasonal, simulation_dates
from .pbo_comparison import compare_pbo_and_ras, summarize_ras
from .study_figures import save_comparison


def run_simulated_study():
    config = load_config()
    study = config["extension"]
    seeds, windows = study["market_seeds"], study["windows"]
    demo, days, blocks = config["seed"], config["n_days"], config["blocks"]
    grid = matched_strategy_grid(simulation_dates(days))
    ras = dict(B=study["sign_draws"], delta=study["delta"], sign_seed=study["sign_seed"])
    rows, controls, search = [], [], []
    for seed in dict.fromkeys([*seeds, demo]):
        print(f"Simulated market pair {seed}", flush=True)
        horizon = windows[-1] if seed in seeds else days
        dates = simulation_dates(horizon)
        for scenario, walk in (("no_signal", random_walk), ("seasonal", random_walk_seasonal)):
            prices = pd.Series(walk(horizon, seed=seed), index=dates)
            pnl = generate_strategy_returns(prices, grid)
            if not pnl.columns.equals(pd.Index(grid.strategy_id)):
                raise ValueError("Simulated P&L must contain the predetermined strategy IDs in order.")
            baseline = pnl.iloc[:days]
            estimates = compare_pbo_and_ras(baseline, study["block_counts"], **ras)
            for estimate in estimates:
                if estimate["n_strategies"] != pnl.shape[1]:
                    raise ValueError("The matched design requires the same fixed universe in every split.")
                rows.append(dict(seed=seed, scenario=scenario, **estimate))
            full = next(r for r in estimates if r["S"] == blocks)
            if seed == demo:
                subset = study["search_subset"]
                if subset >= pnl.shape[1]:
                    raise ValueError("search_subset must be smaller than the full strategy universe.")
                small = summarize_ras(baseline.iloc[:, :subset], **ras)
                for size, scores in ((subset, small), (pnl.shape[1], full)):
                    search.append(dict(seed=seed, scenario=scenario, T=days, n_strategies=size,
                                       **{key: scores[key] for key in small}))
            if seed in seeds:
                for size in windows:
                    if size == days:
                        n_splits, pbo = full["n_splits"], full["pbo"]
                    else:
                        splits = run_cscv(pnl.iloc[:size], S=blocks)
                        if not splits.attrs["eligibility"]["eligible"].all():
                            raise ValueError(f"The simulated strategy universe changed at T={size}.")
                        n_splits, pbo = len(splits), compute_pbo(splits)
                    controls.append(dict(seed=seed, scenario=scenario, T=size, S=blocks,
                                         n_splits=n_splits, n_strategies=pnl.shape[1],
                                         below_median_splits=round(pbo * n_splits), pbo=pbo))

    results = pd.DataFrame(rows)
    save_comparison(results, paths.EXTENSION_DIR, seeds, demo, blocks)
    tables = paths.EXTENSION_DIR / "tables"
    pd.DataFrame(controls).sort_values(["T", "seed", "scenario"]).to_csv(
        tables / "simulated_pbo_by_window.csv", index=False)
    pd.DataFrame(search).to_csv(tables / "ras_search_size.csv", index=False)
    sensitivity = results.loc[results["seed"].isin(seeds),
                              ["seed", "scenario", "T", "S", "n_splits", "n_strategies", "pbo"]]
    save_sensitivity(sensitivity, paths.RESULT_DIR / "pbo_sensitivity.csv")
