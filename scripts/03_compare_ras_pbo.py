"""Reproduce the paired RAS and PBO results for the full simulated study."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from backtest_overfitting import paths
from backtest_overfitting.main import get_prices, get_strategies
from ras.pbo_comparison import compare_pbo_and_ras


def plot_winning_sharpe(baseline):
    """Compare the mean winning Sharpe before and after RAS on the 20 paired markets."""
    metrics = ["best_empirical_sharpe", "best_adjusted_bound"]
    sweep = baseline.loc[baseline["seed"].between(0, 19)]
    means = sweep.groupby("scenario")[metrics].mean()
    paper = "#F8F7F2"
    figure = Figure(figsize=(11.2, 4), facecolor=paper)
    ax = figure.subplots()
    ax.set_facecolor(paper)
    ax.grid(axis="y", color="#D9E1DD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#63767A", linewidth=1.2)

    for scenario, label, color, marker, lift in (
        ("no_signal", "No signal", "#89501F", "s", -3),
        ("seasonal", "Seasonal signal", "#075E57", "o", 3),
    ):
        raw, adjusted = means.loc[scenario]
        ax.plot([0, 1], [raw, adjusted], label=label, color=color,
                marker=marker, markersize=7, linewidth=2.5)
        # Put values beyond the line endpoints so they stay clear of both series.
        for x, value, dx, align in ((0, raw, -11, "right"), (1, adjusted, 11, "left")):
            ax.annotate(f"{value:+.3f}".replace("-", "−"), (x, value),
                        xytext=(dx, lift), textcoords="offset points",
                        ha=align, va="center", color=color, weight="bold", fontsize=15,
                        bbox={"facecolor": paper, "edgecolor": "none", "pad": 1})

    ax.set(xlim=(-0.24, 1.24), ylim=(-0.57, 0.23))
    ax.set_xticks([0, 1], ["Raw Sharpe", "After RAS"], weight="bold")
    ax.set_yticks([-0.4, -0.2, 0, 0.2])
    ax.tick_params(axis="both", length=0, pad=8, labelsize=14, colors="#203D46")
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2,
              frameon=False, fontsize=14, handlelength=1.8)
    figure.subplots_adjust(left=0.075, right=0.975, top=0.82, bottom=0.16)
    return figure


def save_comparison(results, output_dir):
    """Write the seed-level table and the figures for the 10-block replication."""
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
        sharpe_image = Path(staging) / "ras_winning_sharpe.png"
        results.to_csv(csv, index=False)
        figure.savefig(image, dpi=180)
        plot_winning_sharpe(baseline).savefig(sharpe_image, dpi=220)
        csv.replace(output_dir / csv.name)
        image.replace(output_dir / image.name)
        sharpe_image.replace(output_dir / sharpe_image.name)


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
    print(f"Saved {len(rows)} comparisons and the 10-block figures to {output_dir}")


if __name__ == "__main__":
    main()
