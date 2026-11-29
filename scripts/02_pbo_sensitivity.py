"""Measure PBO across paired simulation seeds and CSCV block counts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtest_overfitting import paths
from backtest_overfitting.cscv import DEFAULT_BLOCKS, split_blocks
from backtest_overfitting.main import get_prices, get_strategies, run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(20))
    parser.add_argument("--blocks", nargs="+", type=int, default=(4, 8, DEFAULT_BLOCKS))
    parser.add_argument("--n-days", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=paths.RESULT_DIR / "pbo_sensitivity.csv")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.blocks)) != len(args.blocks):
        parser.error("Seeds and block counts must each be distinct.")
    if args.n_days < 1:
        parser.error("The observation count must be positive.")
    try:
        observations = np.empty((args.n_days, 1))
        for blocks in args.blocks:
            split_blocks(observations, S=blocks)
    except ValueError as error:
        parser.error(str(error))

    rows = []
    with TemporaryDirectory(prefix="pbo-sensitivity-") as directory:
        raw = Path(directory) / "raw"
        processed = Path(directory) / "processed"
        for index, seed in enumerate(args.seeds, 1):
            print(f"Seed {seed} ({index}/{len(args.seeds)})", flush=True)
            get_prices(raw, seed=seed, n_days=args.n_days)
            _, no_signal, seasonal = get_strategies(processed, raw)
            for scenario, pnl in (("no_signal", no_signal), ("seasonal", seasonal)):
                for blocks in args.blocks:
                    splits = run_cscv(pnl, S=blocks)
                    rows.append({
                        "seed": seed,
                        "scenario": scenario,
                        "T": len(pnl),
                        "S": blocks,
                        "n_splits": len(splits),
                        "n_strategies": int(splits["n_strategies"].iloc[0]),
                        "pbo": compute_pbo(splits),
                    })

    results = pd.DataFrame(rows)
    summary = results.groupby(["S", "scenario"], as_index=False).agg(
        n_seeds=("seed", "size"),
        mean_pbo=("pbo", "mean"),
        sd_pbo=("pbo", "std"),
        min_pbo=("pbo", "min"),
        max_pbo=("pbo", "max"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    results.to_csv(args.output, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved {len(results)} PBO estimates to {args.output} and the summary to {summary_path}.")


if __name__ == "__main__":
    main()
