
"""
Run CSCV/PBO on real S&P 500 index data from WRDS.

Uses the existing strategy-generation and PBO implementations.

Run from repository root:

    PYTHONPATH=src python3 -m backtest_overfitting.real_data_experiment \
        --strategies 20 --S 10
"""

import argparse
from pathlib import Path

import pandas as pd

from . import paths
from .real_strategies import generate_real_strategy_returns
from .main import run_cscv
from .overfit_statistics import compute_pbo


def run_real_pbo(
    csv_path=None,
    n_strategies=20,
    S=10,
):
    """
    Generate real-data strategy P&L and calculate PBO.

    Parameters
    ----------
    csv_path : str or Path, optional
        Location of the locally downloaded WRDS CSV.
    n_strategies : int or None
        Number of candidate configurations to test.
        None uses all configurations available from
        generate_real_strategy_returns().
    S : int
        Number of CSCV blocks. Must be even.

    Returns
    -------
    summary : pandas.DataFrame
        Summary of the real-data experiment.
    cscv_results : pandas.DataFrame
        Detailed CSCV output.
    """

    if csv_path is None:
        csv_path = (
            paths.ROOT
            / "data"
            / "raw"
            / "sp500"
            / "sp500_wrds.csv"
        )

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"WRDS CSV not found: {csv_path}\n"
            "Run get_real_data.py before this experiment."
        )

    # Validate the CSCV block count.
    if S < 2 or S % 2 != 0:
        raise ValueError("S must be an even integer >= 2.")

    # --------------------------------------------------
    # Step 1: Generate strategy returns from real prices
    # --------------------------------------------------

    configurations, returns = generate_real_strategy_returns(
        csv_path=csv_path,
        n_days=1000,
        n_strategies=n_strategies,
    )

    if returns.shape[1] < 2:
        raise ValueError(
            "At least two retained strategies are required."
        )

    # --------------------------------------------------
    # Step 2: Align observations for CSCV
    # --------------------------------------------------

    original_rows = len(returns)

    usable_rows = (original_rows // S) * S

    if usable_rows < S:
        raise ValueError(
            f"Not enough observations for S={S} CSCV blocks."
        )

    # Remove trailing observations so all blocks
    # contain the same number of trading dates.
    returns = returns.iloc[:usable_rows].copy()

    trimmed_rows = original_rows - usable_rows

    print("\nCSCV Data Preparation")
    print("Original observations:", original_rows)
    print("Observations retained:", usable_rows)
    print("Observations trimmed:", trimmed_rows)
    print("Strategies:", returns.shape[1])
    print("CSCV blocks:", S)

    # --------------------------------------------------
    # Step 3: Run existing CSCV and calculate PBO
    # --------------------------------------------------

    print("\nRunning CSCV...")

    cscv_results = run_cscv(
        returns,
        S=S,
    )

    pbo = compute_pbo(cscv_results)

    # --------------------------------------------------
    # Step 4: Save results
    # --------------------------------------------------

    output_dir = (
        paths.ROOT
        / "results"
        / "replication"
        / "sp500"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove DataFrame metadata before saving.
    records = cscv_results.copy()
    records.attrs = {}

    records.to_parquet(
        output_dir / "cscv.parquet",
        index=False,
    )

    summary = pd.DataFrame([{
        "dataset": "sp500",
        "start_date": str(returns.index.min().date()),
        "end_date": str(returns.index.max().date()),
        "n_observations": len(returns),
        "n_strategies": returns.shape[1],
        "n_configurations": len(configurations),
        "S": S,
        "trimmed_observations": trimmed_rows,
        "pbo": pbo,
    }])

    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    # --------------------------------------------------
    # Step 5: Display results
    # --------------------------------------------------

    print("\nS&P 500 PBO Results")
    print(summary.to_string(index=False))

    print("\nResults saved to:")
    print(output_dir)

    return summary, cscv_results


def main():
    parser = argparse.ArgumentParser(
        description="Run PBO on real WRDS S&P 500 data."
    )

    parser.add_argument(
        "--strategies",
        type=int,
        default=20,
        help="Number of candidate strategy configurations.",
    )

    parser.add_argument(
        "--S",
        type=int,
        default=10,
        help="Even number of CSCV blocks.",
    )

    args = parser.parse_args()

    run_real_pbo(
        n_strategies=args.strategies,
        S=args.S,
    )


if __name__ == "__main__":
    main()
