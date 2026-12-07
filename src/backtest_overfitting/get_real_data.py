
"""
Download historical S&P 500 index prices from WRDS.

Requires:
    pip install wrds

Run from the repository root:
    python3 -m backtest_overfitting.get_real_data

The script retrieves daily S&P 500 index levels from
CRSP and saves them to data/raw/sp500/sp500_wrds.csv.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from . import paths
from .config import load_config


def download_sp500(
    start_date=None,
    end_date=None,
    output_path=None,
):
    """Download daily S&P 500 prices from WRDS."""

    study = load_config()["extension"]
    start_date = start_date or study["wrds_start"]
    end_date = end_date or study["wrds_end"]
    output_path = Path(output_path) if output_path is not None else paths.WRDS_CSV
    try:
        import wrds
    except ModuleNotFoundError as error:
        if error.name != "wrds":
            raise
        raise SystemExit("Install the WRDS client with: python -m pip install -e '.[wrds]'") from error

    # Connect to WRDS; authentication is handled by WRDS
    db = wrds.Connection()

    try:
        query = """
            SELECT
                caldt AS date,
                spindx AS price,
                sprtrn AS daily_return
            FROM crsp.dsp500_v2
            WHERE caldt BETWEEN %(start_date)s AND %(end_date)s
              AND spindx IS NOT NULL
            ORDER BY caldt
        """

        data = db.raw_sql(
            query,
            params={
                "start_date": start_date,
                "end_date": end_date,
            },
            date_cols=["date"],
        )

    finally:
        db.close()

    if data.empty:
        raise ValueError("WRDS returned no S&P 500 observations.")

    data["price"] = pd.to_numeric(data["price"], errors="raise")

    if (data["price"] <= 0).any():
        raise ValueError("S&P 500 index levels must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(mode="w", dir=output_path.parent, delete=False) as staged:
        temporary = Path(staged.name)
    try:
        data.to_csv(temporary, index=False)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)

    print("S&P 500 download completed.")
    print(f"Observations: {len(data)}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"Saved to: {output_path}")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Download daily S&P 500 prices from WRDS."
    )
    parser.add_argument("--start", help="First query date (default: project configuration)")
    parser.add_argument("--end", help="Last query date (default: project configuration)")
    parser.add_argument("--if-missing", action="store_true", help="Reuse an existing local CSV")

    args = parser.parse_args()
    if args.if_missing and paths.WRDS_CSV.is_file():
        print(f"Using local WRDS CSV: {paths.WRDS_CSV}")
        return

    download_sp500(
        start_date=args.start,
        end_date=args.end,
    )


if __name__ == "__main__":
    main()
