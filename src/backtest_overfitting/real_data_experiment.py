"""Run an exploratory CSCV subset on the index. The matched study uses sp500_study."""
import argparse
from pathlib import Path

import pandas as pd

from . import paths
from .config import load_config
from .cscv import run_cscv
from .overfit_statistics import compute_pbo
from .real_strategies import generate_real_strategy_returns


def run_real_pbo(csv_path=None, n_strategies=20, S=None):
    """Return the PBO summary and splits for a subset on the real trading calendar."""
    config = load_config()
    source = paths.WRDS_CSV if csv_path is None else Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. Run python scripts/00_get_data.py first.")
    if S is None:
        S = config["blocks"]
    if S < 2 or S % 2:
        raise ValueError("S must be an even integer of at least 2.")

    grid, pnl = generate_real_strategy_returns(
        source, calibration_days=config["extension"]["calibration_days"],
        n_days=config["n_days"], n_strategies=n_strategies)
    usable = len(pnl) // S * S
    if usable < S or pnl.shape[1] < 2:
        raise ValueError("The pilot needs at least one observation per block and two strategies.")
    sample = pnl.iloc[:usable]
    splits = run_cscv(sample, S=S)
    summary = pd.DataFrame([dict(
        dataset="sp500", start_date=str(sample.index[0].date()), end_date=str(sample.index[-1].date()),
        n_observations=usable, n_strategies=sample.shape[1], n_configurations=len(grid),
        S=S, trimmed_observations=len(pnl) - usable, pbo=compute_pbo(splits))])

    output = paths.EXTENSION_DIR / "tables" / "sp500_pilot"
    output.mkdir(parents=True, exist_ok=True)
    records = splits.copy()
    records.attrs.clear()
    records.to_parquet(output / "cscv.parquet", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))
    return summary, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategies", type=int, default=20)
    parser.add_argument("--S", type=int, help="Even number of CSCV blocks (default: project configuration)")
    args = parser.parse_args()
    run_real_pbo(n_strategies=args.strategies, S=args.S)


if __name__ == "__main__":
    main()
