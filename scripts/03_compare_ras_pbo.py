"""Reproduce the paired RAS and PBO results for the full simulated study."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from backtest_overfitting import paths
from backtest_overfitting.main import get_prices, get_strategies
from ras.pbo_comparison import compare_pbo_and_ras


def save_comparison(results, output_dir):
    """Write the seed-level table and a paired figure for the 10-block replication."""
    baseline = results.loc[results["S"] == 10]
    figure = Figure(figsize=(9.2, 4.3), facecolor="white")
    pbo_axis, ras_axis = figure.subplots(1, 2)
    for ax, metric, title in (
        (pbo_axis, "pbo", "PBO at 10 blocks"),
        (ras_axis, "best_adjusted_bound", "Best RAS-adjusted Sharpe"),
    ):
        scores = baseline.pivot(index="seed", columns="scenario", values=metric)
        scores = scores[["no_signal", "seasonal"]]
        sweep = scores.loc[list(range(20))]
        seed_lines = ax.plot([0, 1], sweep.T, color="#96ACB3", linewidth=1, alpha=0.8)
        mean, = ax.plot([0, 1], sweep.mean(), color="#006B61", marker="o", linewidth=3)
        demo, = ax.plot([0, 1], scores.loc[42], color="#A74E14", marker="s",
                        linewidth=2, linestyle="--")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1], ["No signal", "Seasonal signal"])
        ax.set_xlim(-0.13, 1.13)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E1E7E8", linewidth=0.8)
        ax.set_axisbelow(True)
    pbo_axis.set_ylim(-0.015, 1.015)
    pbo_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    pbo_axis.set_ylabel("Splits with a below-median winner")
    ras_axis.set_ylabel("Nonannualized Sharpe")
    ras_axis.axhline(0, color="#4B5660", linewidth=1, linestyle=":")
    figure.legend([seed_lines[0], mean, demo], ["Seeds 0–19", "Mean, seeds 0–19", "Replication seed 42"],
                  loc="lower center", ncol=3, frameon=False)
    figure.subplots_adjust(left=0.09, right=0.95, top=0.88, bottom=0.21, wspace=0.40)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        csv = Path(staging) / "ras_pbo_by_seed.csv"
        image = Path(staging) / "ras_pbo_seed_comparison.png"
        results.to_csv(csv, index=False)
        figure.savefig(image, dpi=180)
        csv.replace(output_dir / csv.name)
        image.replace(output_dir / image.name)


def main():
    rows = []
    with TemporaryDirectory(prefix="ras-pbo-") as directory:
        raw = Path(directory) / "raw"
        processed = Path(directory) / "processed"
        for seed in (*range(20), 42):
            print(f"Market seed {seed}", flush=True)
            get_prices(raw, seed=seed, n_days=1000)
            _, no_signal, seasonal = get_strategies(processed, raw)
            for scenario, pnl in (("no_signal", no_signal), ("seasonal", seasonal)):
                estimates = compare_pbo_and_ras(pnl, (4, 8, 10), B=1000, delta=0.1, sign_seed=42)
                rows.extend({"seed": seed, "scenario": scenario, **estimate} for estimate in estimates)

    output_dir = paths.ROOT / "report"
    save_comparison(pd.DataFrame(rows), output_dir)
    print(f"Saved {len(rows)} comparisons and the 10-block figure to {output_dir}")


if __name__ == "__main__":
    main()
