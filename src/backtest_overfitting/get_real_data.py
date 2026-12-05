
"""
Download historical S&P 500 index prices from WRDS.

Requires:
    pip install wrds

Run from the repository root:
    python3 -m backtest_overfitting.get_real_data

The script retrieves daily S&P 500 index levels from
CRSP and saves them to data/raw/sp500/sp500_wrds.csv.
"""

from pathlib import Path
import argparse

import pandas as pd
import wrds

from . import paths


def download_sp500(
    start_date="2000-01-01",
    end_date="2026-11-30",
    output_path=None,
):
    """Download daily S&P 500 prices from WRDS."""

    if output_path is None:
        output_path = paths.ROOT / "data" / "raw" / "sp500" / "sp500_wrds.csv"

    output_path = Path(output_path)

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

    data.to_csv(output_path, index=False)

    print("S&P 500 download completed.")
    print(f"Observations: {len(data)}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"Saved to: {output_path}")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Download daily S&P 500 prices from WRDS."
    )
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2026-11-30")

    args = parser.parse_args()

    download_sp500(
        start_date=args.start,
        end_date=args.end,
    )


if __name__ == "__main__":
    main()
