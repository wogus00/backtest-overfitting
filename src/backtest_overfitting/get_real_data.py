"""Download, validate and read daily CRSP S&P 500 index prices from WRDS."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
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


def load_wrds_prices(csv_path, date_col, price_col):
    """
    Convert a WRDS S&P 500 CSV into the price format
    expected by the existing strategy generator.

    Returns
    -------
    pd.Series
        Date-indexed price levels, named "price".
    """
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    raw = pd.read_csv(csv_path)

    required = {date_col, price_col}
    missing = required.difference(raw.columns)

    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    dates = pd.to_datetime(raw[date_col], errors="coerce")
    prices = pd.to_numeric(raw[price_col], errors="coerce")

    data = pd.DataFrame({
        "date": dates,
        "price": prices,
    })

    # Reject malformed or missing observations.
    if data.isna().any().any():
        raise ValueError("WRDS data contains invalid dates or prices.")

    if (data["price"] <= 0).any():
        raise ValueError("Index levels must be positive.")

    if data["date"].duplicated().any():
        raise ValueError("Duplicate trading dates found.")

    data = data.sort_values("date").reset_index(drop=True)

    if len(data) < 2:
        raise ValueError("At least two price observations are required.")

    result = pd.Series(
        data["price"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(data["date"]),
        name="price",
    )

    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite price values found.")

    return result


def save_processed_prices(prices, output_path):
    """
    Save prices in the same date/price schema
    used by the synthetic experiment.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame = prices.rename_axis("date").reset_index()
    frame.to_parquet(output_path, index=False)

    return output_path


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
