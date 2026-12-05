from pathlib import Path

import pandas as pd
import numpy as np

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


if __name__ == "__main__":
    import wrds

    print("Connecting to WRDS...")
    db = wrds.Connection()
    try:
        print("Connected successfully!")
        print("Available CRSP-related libraries:")
        print([lib for lib in db.list_libraries() if "crsp" in lib.lower()])
    finally:
        db.close()
