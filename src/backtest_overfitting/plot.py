"""Rebuild the replication figures and pooled dominance tests from saved runs.

    python -m backtest_overfitting.plot --experiment demo_experiment --seed 42
"""
import argparse
import math

import numpy as np
import pandas as pd

from . import paths
from .performance_metrics import (
    METRICS, calendar_day_weights, column_pnl_ratios, evaluate_pnl_strategies, validate_metric,
)


def require_finite(frame, columns, label):
    if frame.empty or not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: expected nonempty, finite {columns}")


def pooled_dominance(returns, saved_cscv, S, metric="sharpe"):
    """Pool individual scores across every OOS split of the saved universe."""
    from .cscv import split_blocks, generate_combinations
    from .overfit_statistics import stochastic_dominance
    from tqdm import tqdm

    blocks = split_blocks(returns.to_numpy(dtype=float), S)
    combinations = generate_combinations(S)
    if len(saved_cscv) != len(combinations) or not np.array_equal(saved_cscv.split_id, np.arange(len(combinations))):
        raise ValueError("Saved CSCV rows must contain every split in generation order.")
    if not returns.columns.is_unique or not saved_cscv.strategy_id.isin(returns.columns).all():
        raise ValueError("Saved winners must belong to the fixed strategy universe.")
    winners = returns.columns.get_indexer(saved_cscv.strategy_id)
    days = np.split(calendar_day_weights(returns.index), S)
    # The pooled benchmark gives each strategy one score per split.
    pooled = np.empty((len(combinations), returns.shape[1]))
    for split, (_, oos) in enumerate(tqdm(combinations, desc="Pooling OOS scores", unit="split")):
        sample = np.vstack([blocks[i] for i in oos])
        scores = column_pnl_ratios(sample, sum(days[i].sum() for i in oos), metric)
        if not np.isfinite(scores).all():
            raise ValueError(f"Split {split}: undefined OOS scores in the saved universe.")
        if (not np.isclose(scores[winners[split]], saved_cscv.performance_oos.iloc[split], rtol=1e-10, atol=1e-12)
                or not np.isclose(scores.mean(), saved_cscv.benchmark_oos.iloc[split], rtol=1e-10, atol=1e-12)):
            raise ValueError(f"Split {split}: replayed OOS scores disagree with the saved experiment.")
        pooled[split] = scores
    result = stochastic_dominance(saved_cscv, benchmark_scores=pooled.ravel())
    curve = pd.DataFrame({"score": result["x"], "cdf_selected": result["cdf_selected"],
                          "cdf_pooled": result["cdf_benchmark"],
                          "integrated_cdf_difference": result["sd2"]})
    summary = {"benchmark": "pooled_oos_strategy_scores", "selected_count": len(saved_cscv),
               "benchmark_count": pooled.size,
               "first_order_dominance_vs_pooled": result["first_order_dominance"],
               "second_order_dominance_vs_pooled": result["second_order_dominance"]}
    return curve, summary


def load_dataset(experiment, seed, name, metric="sharpe"):
    validate_metric(metric)
    scores = paths.tables_dir(experiment, seed) / name / metric
    cscv = pd.read_parquet(scores / "cscv.parquet")
    if "oos_total_pnl" not in cscv:
        raise ValueError(f"{name}: expected price-unit P&L results. Run make reproduce.")
    performance = pd.read_parquet(scores / "performance.parquet")
    summary = pd.read_csv(scores / "summary.csv").iloc[0]
    if summary["metric"] != metric:
        raise ValueError(f"{name}: expected {metric} results.")
    require_finite(cscv, ["performance_is", "performance_oos", "logit"], name)
    candidates = performance.loc[np.isfinite(performance[metric])]
    if candidates.empty:
        raise ValueError(f"{name}: no finite full-sample {metric.title()} ratios")
    best = candidates.loc[candidates[metric].idxmax()]
    returns = pd.read_parquet(paths.processed_dir(experiment, seed) / "returns" / f"{name}.parquet")
    sid = best["strategy_id"]
    if sid not in returns.columns:
        raise ValueError(f"{name}: strategy ID {sid} missing from returns")
    price_frame = pd.read_parquet(
        paths.data_dir(experiment, seed) / f"{name}.parquet"
    )
    prices = price_frame["price"]
    if len(prices) != len(returns) or not returns.index.is_unique:
        raise ValueError(f"{name}: prices and return dates do not align")
    if "date" not in price_frame or not returns.index.equals(pd.DatetimeIndex(price_frame["date"])):
        raise ValueError(f"{name}: stored price dates do not match P&L dates")
    require_finite(returns[[sid]].dropna(), [sid], name)
    expected = evaluate_pnl_strategies(returns[[sid]], metric)[metric].iloc[0]
    if not np.isclose(best[metric], expected):
        raise ValueError(f"{name}: full-sample {metric.title()} disagrees with recorded P&L")
    eligibility = pd.read_parquet(scores / "eligibility.parquet")
    ids = eligibility.loc[eligibility.eligible, "strategy_id"]
    if set(performance.strategy_id) != set(ids) or not cscv.strategy_id.isin(ids).all():
        raise ValueError(f"{name}: inconsistent eligible strategy universe")
    if not cscv.n_strategies.eq(len(ids)).all():
        raise ValueError(f"{name}: inconsistent CSCV strategy count")
    require_finite(prices.to_frame(), ["price"], name)
    splits = [s for s in range(2, 34, 2) if math.comb(s, s // 2) == len(cscv)]
    if len(splits) != 1 or len(returns) % splits[0]:
        raise ValueError(f"{name}: invalid equal-block CSCV split count")
    pbo = (cscv["logit"] < 0).mean()
    loss = (cscv["performance_oos"] < 0).mean()
    if not np.isclose(pbo, summary["pbo"]):
        raise ValueError(f"{name}: saved PBO disagrees with logits")
    if not np.isclose(loss, summary["probability_below_oos_benchmark"]) or summary["oos_score_benchmark"] != 0:
        raise ValueError(f"{name}: saved probability of negative {metric.title()} disagrees")
    if "probability_of_loss" in summary and not np.isclose(loss, summary["probability_of_loss"]):
        raise ValueError(f"{name}: paper loss probability disagrees with OOS scores")
    dominance, dominance_summary = pooled_dominance(returns[ids], cscv, splits[0], metric)
    return dict(cscv=cscv, dominance=dominance, summary=summary, best=best,
                dominance_summary=dominance_summary,
                returns=returns[sid], prices=prices.to_numpy(),
                T=len(returns), N=len(ids), S=splits[0])


PAPER_STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "axes.linewidth": .45, "axes.spines.top": True, "axes.spines.right": True,
    "axes.grid": False, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.width": .45,
    "ytick.major.width": .45, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": .55, "legend.fontsize": 7, "legend.framealpha": 1,
    "legend.fancybox": False, "legend.edgecolor": "black",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}
BOX = dict(boxstyle="round,pad=0.25,rounding_size=0.08", facecolor="white",
           edgecolor="black", linewidth=.45)


def plot_backtest(ax, data):
    import matplotlib.dates as mdates
    from scipy.stats import kurtosis, skew

    returns = data["returns"]
    cumulative = returns.fillna(0.).cumsum()
    ax.plot(returns.index, cumulative,
            color="blue", label="Strategy")
    prices_ax = ax.twinx()
    prices_ax.plot(returns.index, data["prices"],
                   color="green", linestyle=":", linewidth=.5, label="Underlying")
    prices_ax.set_ylabel("Prices")
    prices_ax.tick_params(left=False)
    # Keep the twin-axis price curve behind the callout and legend.
    ax.set_zorder(prices_ax.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylabel("Cumulative P&L (price units)")
    ax.set_title("Backtested performance")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", labelrotation=90, pad=2)
    ax.margins(x=.02)
    observations = returns.dropna()
    frequency = len(observations) * 365.25 / ((returns.index[-1] - returns.index[0]).days + 1)
    if data["summary"]["metric"] == "sharpe":
        # The paper's PSR z statistic is specific to Sharpe.
        sr = observations.mean() / observations.std(ddof=0)
        variance = 1 - skew(observations) * sr + (kurtosis(observations, fisher=False) - 1) * sr**2 / 4
        psr_stat = sr * np.sqrt(len(observations) - 1) / np.sqrt(variance) if variance > 0 else np.nan
        annotation = f"SR={data['best']['sharpe']:.2f} PSR={psr_stat:.2f}"
    else:
        annotation = f"Sortino={data['best']['sortino']:.2f}"
    annotation += f" Freq={frequency:.2f}"
    ax.text(.04, .94, annotation, transform=ax.transAxes, va="top", bbox=BOX)
    lines = ax.get_lines() + prices_ax.get_lines()
    legend = ax.legend(lines, [line.get_label() for line in lines], loc="center left")
    legend.get_frame().set_linewidth(.45)
    return prices_ax


def plot_degradation(ax, data):
    c = data["cscv"]
    x, y = c["performance_is"], c["performance_oos"]
    ax.scatter(x, y, s=5, facecolors="red", edgecolors="black", linewidths=.25)
    summary = data["summary"]
    label = "SR" if summary["metric"] == "sharpe" else "Sortino"
    if len(x) > 2 and np.ptp(x) > 0:
        line = np.array([x.min(), x.max()])
        ax.plot(line, summary["degradation_intercept"] + summary["degradation_slope"] * line,
                color="black", linewidth=.5)
        adjusted_r2 = 1 - (1 - summary["degradation_r2"]) * (len(x) - 1) / (len(x) - 2)
        regression = (f"[{label} OOS]={summary['degradation_intercept']:.2f}"
                      f"{summary['degradation_slope']:+.2f}*[{label} IS]+err | adjR²={adjusted_r2:.2f}")
    else:
        regression = "Regression undefined (constant or insufficient IS scores)"
    ax.text(.04, .94, regression, transform=ax.transAxes, va="top", fontsize=9, bbox=BOX)
    ax.text(.04, .04, f"Prob[{label} OOS<0]={(y < 0).mean():.2f}",
            transform=ax.transAxes, va="bottom", bbox=BOX)
    ax.set(xlabel=f"{label} IS", ylabel=f"{label} OOS", title="OOS performance degradation")
    ax.margins(x=.06, y=.18)


def plot_logits(ax, data):
    from matplotlib.ticker import FormatStrFormatter

    values = data["cscv"]["logit"].to_numpy()
    # Zero is the PBO cutoff, so it falls on a bin edge.
    extent = max(6, 2 * math.ceil(np.abs(values).max() / 2))
    bins = np.linspace(-extent, extent, 51)
    heights, _, _ = ax.hist(values, bins=bins, density=True, color="#459b45",
                            edgecolor="black", linewidth=.3)
    std = values.std(ddof=0)
    peak = heights.max()
    if std > 0:
        x = np.linspace(-extent, extent, 600)
        density = np.exp(-.5 * ((x - values.mean()) / std)**2) / (std * np.sqrt(2 * np.pi))
        ax.plot(x, density, color="red", linestyle=":", linewidth=.6)
        peak = max(peak, density.max())
    ax.text(.04, .94, f"Prob Overfit={data['summary']['pbo']:.2f}",
            transform=ax.transAxes, va="top", bbox=BOX)
    ax.set(xlabel="Logits", ylabel="Frequency", title="Rank logits",
           xlim=(-extent, extent), ylim=(0, peak * 1.12))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def plot_dominance(ax, data):
    from matplotlib.ticker import FormatStrFormatter

    d = data["dominance"].sort_values("score")
    x = d["score"].to_numpy()
    ax.step(x, d["cdf_selected"], where="post", color="blue", linestyle=":", label="optimized")
    ax.step(x, d["cdf_pooled"], where="post", color="red", linestyle="--", label="non-optimized (pooled)")
    area_ax = ax.twinx()
    area_ax.plot(x, d["integrated_cdf_difference"], color="green", linestyle=":", label="SD2")
    area_ax.set_ylabel("2nd Order Stoch. Dominance")
    area_ax.tick_params(left=False)
    ax.set_zorder(area_ax.get_zorder() + 1)
    ax.patch.set_visible(False)
    area_ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    label = "SR" if data["summary"]["metric"] == "sharpe" else "Sortino"
    ax.set(xlabel=f"{label} optimized vs. non-optimized", ylabel="Frequency",
           title="OOS cumulative distribution", ylim=(0, 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    # Large positive Sortino scores push most of the distribution to the left.
    legend_position = "center" if data["summary"]["metric"] == "sortino" else "center left"
    for axis, position in [(ax, legend_position), (area_ax, "center right")]:
        axis.legend(loc=position).get_frame().set_linewidth(.45)
    return area_ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="demo_experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", choices=METRICS, default="sharpe")
    args = parser.parse_args()
    plot_experiment(args.experiment, args.seed, metric=args.metric)


def plot_experiment(experiment, seed, *, metric="sharpe"):
    datasets = [load_dataset(experiment, seed, name, metric)
                for name in ("no_signal", "seasonal")]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = paths.figures_dir(experiment, seed)
    tables = paths.tables_dir(experiment, seed)
    if metric != "sharpe":
        output = output / metric
        tables = tables / metric
    output.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    for label, data in zip(("no_signal", "seasonal"), datasets):
        data["dominance"].to_parquet(tables / f"{label}_pooled_dominance.parquet", index=False)
    pd.DataFrame([{"scenario": label, **data["dominance_summary"]}
                  for label, data in zip(("no_signal", "seasonal"), datasets)]).to_csv(
                      tables / "pooled_dominance_summary.csv", index=False)
    plots = [("backtest", plot_backtest), ("degradation", plot_degradation),
             ("logits", plot_logits), ("dominance", plot_dominance)]
    with plt.rc_context(PAPER_STYLE):
        for label, data in zip(["no_signal", "seasonal"], datasets):
            scenario = "No signal" if label == "no_signal" else "Seasonal signal"
            for name, draw in plots:
                fig, ax = plt.subplots(figsize=(7, 5))
                draw(ax, data)
                ax.set_title(f"{scenario}: {ax.get_title()}")
                fig.tight_layout()
                fig.savefig(output / f"{label}_{name}.png", dpi=250)
                plt.close(fig)
        fig, axes = plt.subplots(4, 2, figsize=(14, 17))
        fig.subplots_adjust(left=.08, right=.91, bottom=.055, top=.94, hspace=.45, wspace=.5)
        for col, data in enumerate(datasets):
            for row, (_, draw) in enumerate(plots):
                draw(axes[row, col], data)
        fig.text(.28, .98, "No signal", ha="center", va="top", fontsize=13)
        fig.text(.73, .98, "Seasonal signal", ha="center", va="top", fontsize=13)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"comparison.{suffix}", dpi=200)
        plt.close(fig)
    print(f"Saved individual PNG figures and comparison.png/comparison.pdf to {output}")


if __name__ == "__main__":
    main()
