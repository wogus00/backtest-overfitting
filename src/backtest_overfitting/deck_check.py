"""Compare deck tables, chart values and numeric callouts with research outputs."""
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import paths
from .config import load_config
from .cscv import generate_combinations


DRAWING = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
CHART = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"


def _table(slide):
    return [["".join(t.text or "" for t in cell.iter(DRAWING + "t"))
             for cell in row.iter(DRAWING + "tc")] for row in slide.iter(DRAWING + "tr")]


def _match(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} has {actual!r} in the deck and {expected!r} after rebuilding.")


def _signed(value, digits=3):
    return f"{value:+.{digits}f}".replace("-", "−")


def check_deck():
    config = load_config()
    study = config["extension"]
    report = paths.ROOT / "report"
    tables = paths.EXTENSION_DIR / "tables"
    results = {}
    for name, keys in {
        "ras_pbo_by_seed": ["seed", "scenario", "S"],
        "simulated_pbo_by_window": ["T", "seed", "scenario"],
        "sp500_pbo_comparison": ["S"], "sp500_pbo_by_window": ["T"], "sp500_ras_by_window": ["T"],
    }.items():
        snapshot = pd.read_csv(report / f"{name}.csv").sort_values(keys).reset_index(drop=True)
        built = pd.read_csv(tables / f"{name}.csv").sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(built, snapshot, rtol=1e-10, atol=1e-12, obj=name)
        results[name] = built

    replication = paths.tables_dir(config["experiment"], config["seed"])
    dominance = pd.read_csv(replication / "pooled_dominance_summary.csv").set_index("scenario")
    _match("Slide 5, seasonal pooled dominance",
           dominance.loc["seasonal", ["first_order_dominance_vs_pooled",
                                      "second_order_dominance_vs_pooled"]].tolist(), [False, True])
    hist = results["sp500_pbo_by_window"].set_index("T")
    ras = results["sp500_ras_by_window"].set_index("T")
    _match("Slide 9, index rules with a positive bound", int(ras.positive_bounds.max()), 0)
    controls = results["simulated_pbo_by_window"].pivot_table(index="T", columns="scenario", values="pbo")
    seeds = results["ras_pbo_by_seed"]
    seeds = seeds[seeds["seed"].isin(study["market_seeds"]) & seeds["S"].eq(config["blocks"])]
    paired = seeds.pivot(index="seed", columns="scenario", values=["pbo", "best_adjusted_bound"])
    n_pairs = len(paired)
    search = pd.read_csv(tables / "ras_search_size.csv").query("scenario == 'seasonal'").sort_values("n_strategies")
    four_block = results["sp500_pbo_comparison"].set_index("S").loc[4]
    index_splits = pd.read_parquet(tables / "sp500_splits/cscv_S4.parquet").set_index("split_id")
    rank_rows = []
    rank_notes = []
    for split_id, halves in enumerate(generate_combinations(4)):
        train, test = [" and ".join("ABCD"[i] for i in half) for half in halves]
        rank = index_splits.at[split_id, "relative_rank"]
        rank_rows.append([train, test, "Bottom half" if rank < 0.5 else "Top half"])
        rank_notes.append(f"{train} ({rank:.2%})")
    longest = ras.iloc[-1]
    longest_pbo = hist.loc[longest.name]
    below_median = f"{longest_pbo.below_median_splits} of {longest_pbo.n_splits}"
    search_penalty = 2 * longest.complexity
    with ZipFile(report / "Backtest Diagnostics.pptx") as deck:
        slides = {i: ET.fromstring(deck.read(f"ppt/slides/slide{i}.xml")) for i in range(1, 17)}
        rep_values = []
        for scenario in ("no_signal", "seasonal"):
            row = pd.read_csv(replication / scenario / "sharpe/summary.csv").iloc[0]
            rep_values.extend(f"{row[k]:.2%}" for k in ("pbo", "probability_of_loss"))
        table = _table(slides[4])[1:]
        _match("Slide 4, replication", [r[-1] for r in table], rep_values)
        # Published inputs are transcribed in README section 5 from Bailey et al. section 6.
        _match("Slide 4, paper", [r[-2] for r in table], ["55%", "≈53%", "13%", "13%"])
        _match("Slide 9", _table(slides[9])[1:],
               [[f"{t:,}", _signed(r.best_empirical_sharpe), _signed(r.best_adjusted_bound)]
                for t, r in ras.iterrows()])
        _match("Slide 11", _table(slides[11])[1:],
               [[f"{t:,}", r.end_date, f"{r.pbo:.2%}", f"{controls.loc[t, 'no_signal']:.2%}",
                 f"{controls.loc[t, 'seasonal']:.2%}"] for t, r in hist.iterrows()])
        _match("Slide 12", [row[1:] for row in _table(slides[12])[1:]],
               [[_signed(v) for v in search.best_empirical_sharpe], [f"{v:.3f}" for v in search.haircut],
                [_signed(v) for v in search.best_adjusted_bound]])
        _match("Slide 14, four-block held-out ranks", _table(slides[14])[1:], rank_rows)

        chart = ET.fromstring(deck.read("ppt/slides/charts/chart1.xml"))
        series = list(chart.iter(CHART + "ser"))
        expected = {"S&P 500": hist.pbo, "Simulated no signal": controls.no_signal,
                    "Simulated seasonality": controls.seasonal}
        _match("Slide 8 series", [s.find(CHART + "tx").find(".//" + CHART + "v").text for s in series],
               list(expected))
        for item, values in zip(series, expected.values()):
            categories = [v.text for v in item.find(CHART + "cat").iter(CHART + "v")]
            _match("Slide 8 dates", categories, [f"{t:,} ({r.end_date[:4]})" for t, r in hist.iterrows()])
            data = [float(v.text) for v in item.find(CHART + "val").iter(CHART + "v")]
            np.testing.assert_allclose(data, values, rtol=1e-10, atol=1e-12, err_msg="Slide 8")
        _match("Slide 7 figure", deck.read("ppt/media/image.png") == (report / "ras_winning_sharpe.png").read_bytes(), True)

        callouts = {
            3: [f"{config['blocks']} equal blocks", f"{hist.n_splits.iloc[0]} splits"],
            5: [f"{g.min():.0%}–{g.max():.2%}" if g.min() == 0 else f"{g.min():.2%}–{g.max():.2%}"
                for _, g in seeds.groupby("scenario").pbo],
            6: [f"{hist.n_strategies.iloc[0]:,} rules", f"{ras.sign_draws.iloc[0]:,} sign draws",
                f"{ras.delta.iloc[0]:.2f}"],
            7: [f"{(paired.pbo.seasonal < paired.pbo.no_signal).sum()} of {n_pairs}",
                f"all {(paired.best_adjusted_bound.seasonal > paired.best_adjusted_bound.no_signal).sum()}",
                *[_signed(x) for x in seeds.groupby("scenario")[["best_empirical_sharpe", "best_adjusted_bound"]].mean().to_numpy().flat]],
            8: [below_median],
            9: [f"{ras.haircut.iloc[0]:.3f}", f"{ras.haircut.iloc[-1]:.3f}"],
            10: [f"{n_pairs} paired simulations", f"{paired.pbo.no_signal.mean():.2%}",
                 f"{paired.pbo.seasonal.mean():.2%}", f"{longest.n_strategies:,} rules",
                 f"{longest.name:,} trading days", f"{below_median} tests", f"{longest_pbo.pbo:.2%}",
                 _signed(longest.best_empirical_sharpe), _signed(longest.best_adjusted_bound)],
            12: [f"{search.best_empirical_sharpe.diff().iloc[-1]:.3f}", f"{search.haircut.diff().iloc[-1]:.3f}"],
            13: [f"{four_block['T']:,} S&P 500 trading days", f"groups of {four_block['T'] // 4} days"],
            14: [f"{four_block.sp500_below_median_splits} of {four_block.n_splits} tests",
                 f"about {four_block.sp500_pbo:.0%}", f"exact PBO is {four_block.sp500_pbo:.2%}", *rank_notes],
            15: [f"{study['sign_draws']:,} replays", f"δ = {study['delta']:.2f}"],
            16: [f"{longest.name:,} S&P 500 trading days", f"{longest.n_strategies:,} rules",
                 f"{below_median} tests", f"{longest_pbo.pbo:.2%}", f"{_signed(longest.best_empirical_sharpe, 2)} Sharpe",
                 _signed(longest.best_adjusted_bound, 2),
                 f"raw Sharpe was {_signed(longest.best_empirical_sharpe, 4)}",
                 f"search adjustment of {_signed(-search_penalty, 4)}",
                 f"sampling adjustment of {_signed(-(longest.haircut - search_penalty), 4)}",
                 f"lower bound of {_signed(longest.best_adjusted_bound, 4)}"],
        }
        for i, phrases in callouts.items():
            notes = ET.fromstring(deck.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            text = " ".join(t.text or "" for root in (slides[i], notes) for t in root.iter(DRAWING + "t"))
            for phrase in phrases:
                if phrase not in text:
                    raise ValueError(f"Slide {i} or its notes is missing the rebuilt value {phrase!r}.")
    print("Verified five aggregate CSVs, the replication and extension tables, the PBO chart and numeric callouts.")
