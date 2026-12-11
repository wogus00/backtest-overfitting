# Backtest Diagnostics in Simulated and Real Markets

**IEOR E4576 final project.** We replicate the two seasonal trading experiments in David H. Bailey, Jonathan M. Borwein, Marcos López de Prado and Qiji Jim Zhu’s *The Probability of Backtest Overfitting*. We then apply Rademacher Anti-Serum (RAS) to the same strategies on the original simulations and on the historical S&P 500 price index. [Paper, Section 6](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) · [Presentation](report/Backtest%20Diagnostics.pptx)

**Team**

_Names and Columbia UNIs to be added by the team._

## 1. Findings

Seasonality reduced the probability of backtest overfitting (PBO) in 18 of 20 paired simulated markets. In all 20 it increased the best RAS-adjusted Sharpe, though even the strongest adjusted score stayed below zero. On the S&P 500, PBO varied from 7.14% to 59.13% as the sample expanded. The longest window had the lowest PBO and a negative best adjusted bound. A winner can rank well against its peers while the search-adjusted evidence for a positive Sharpe remains inconclusive. [Paired simulations](report/ras_pbo_by_seed.csv) · [Historical PBO](report/sp500_pbo_by_window.csv) · [Historical RAS](report/sp500_ras_by_window.csv)

## 2. Baseline and extension design

- **CSCV/PBO.** Split the dated strategy P&L into an even number of equal blocks. For each training half, pick its highest-Sharpe rule and rank that rule on the complementary blocks. PBO is the fraction of splits with a relative rank strictly below one half. The headline uses 10 blocks, giving 252 splits. The replication also measures Sharpe degradation, negative held-out Sharpe and stochastic dominance.
- **Matched search.** A rule specifies a monthly entry day, holding period, stop and direction. Fix the ordered grid from the replication calendar before observing prices and apply the same rules to both simulations and the index. The reported panels have 7,600 eligible strategies. Existing positions earn each day’s price change. The index stop scale uses only the 252 daily changes before the evaluation period.
- **RAS.** On the same dates and eligible columns, fill inactive P&L with zero and divide each rule by its sample standard deviation over that window. This gives nonannualized, full-calendar Sharpe. Flip one sign per date across all rules together and take the best signed mean in each of 1,000 draws. Subtract twice the mean of those maxima and the sampling-error term from each raw Sharpe. The confidence parameter is 0.10. The appendix repeats the adjustment on the first 100 ordered rules and on the full grid. [RAS formula](src/ras/core.py) · [PBO/RAS comparison](src/ras/pbo_comparison.py)
- **Interpretation.** PBO uses recorded price-unit P&L, including entry zeros. Its selection uses only training-block scores. Eligibility requires a defined Sharpe in every half and all 7,600 predetermined rules pass in the reported runs. CSCV can place earlier dates in the held-out half. RAS uses full-window volatility for a retrospective statistic. Its confidence coverage under dependent trading P&L is unverified. The expanding index windows overlap and measure outcomes for one historical path.

## 3. Setup and data

The verified build used Python 3.12.14, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, PyArrow 26.0.0 and Matplotlib 3.11.2. Install from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,wrds]"
```

The `wrds` extra is needed to download CRSP data. With an existing local CSV, or for simulation-only work, `python -m pip install -e ".[dev]"` suffices. Make uses the active environment’s `python3`. To select an interpreter explicitly, use `make reproduce BACKTEST_PYTHON=.venv/bin/python`.

| Source | Acquisition and sample |
| --- | --- |
| Paper simulations | The replication generates additive Gaussian price paths with paired shocks, with and without early-month drift. It follows the authors’ Monday–Thursday simulation calendar. [Generator](src/backtest_overfitting/synthetic_data.py) · [Authors’ companion code](https://www.quantresearch.org/CSCV_3.py.txt) |
| S&P 500 price index | `scripts/00_get_data.py` queries WRDS CRSP `crsp.dsp500_v2`, requesting `caldt`, `spindx` and `sprtrn` from January 1, 2000 through December 31, 2025. Trading P&L uses the closing index level `spindx`. Fresh downloads require a WRDS account with CRSP access. [Download query](src/backtest_overfitting/get_real_data.py) |
| Local input | The downloader writes `data/raw/sp500/sp500_wrds.csv` with columns `date,price,daily_return`. The build reuses an existing CSV. An authorized user can refresh it with `python scripts/00_get_data.py`. Git ignores the raw download and derived strategy panel. |
| Evaluation period | The study sample contains 6,539 index closes. The first 253 levels give 252 calibration changes. The 6,286 remaining sessions start January 3, 2001. The four windows use the first 1,000, 2,000, 4,000 and 6,280 of those sessions. Six final sessions fall outside the longest complete ten-block window. |

The seed list, block counts, RAS draws, search subset, WRDS dates, calibration period and window lengths are in [configs/config.yaml](configs/config.yaml).

## 4. Rebuild and verify

```bash
make reproduce
```

Run this in the activated environment. With a licensed CSV present, the entire build runs offline and took about eight minutes on an Apple M5. On a fresh checkout the first step opens the WRDS login if needed. All reported estimates are computed from prices or simulations. The checked-in CSVs under `report/` are reference copies for the presentation.

| In execution order | Entry point | Approximate runtime on Apple M5 |
| --- | --- | --- |
| Reuse the local CSV or download the pinned CRSP sample | `scripts/00_get_data.py --if-missing` | Under 1 s with a local CSV. The first download also needs WRDS authentication and network time. |
| Rebuild both Section 6 examples, all four CSCV analyses and their figures | `scripts/01_reproduce.py` | About 30 s |
| Rebuild matched PBO/RAS across seeds and block counts, the subset exercise and the simulated controls at every window length | `scripts/03_compare_ras_pbo.py` | About 7–8 min |
| Compare the 1,000-session index experiment with the same simulated runs at each block count | `scripts/04_compare_sp500_pbo.py` | About 3 s |
| Rebuild historical PBO, RAS and split counts for all four windows | `scripts/05_sp500_pbo_windows.py` | About 12 s |

To rebuild and compare the presentation with the results in one invocation, run `make reproduce check-deck`. After a build, `make check-deck` runs the comparison alone. Run `python -m unittest discover -s tests` for the code tests. For work without WRDS access, `make replication simulated` rebuilds the paper and original-data extension. `make sensitivity` runs the multi-seed PBO sweep via `scripts/02_pbo_sensitivity.py`. The full build derives those same tables from its matched runs.

### Repository layout

| Directory | What belongs here |
| --- | --- |
| `scripts/` | The numbered commands in the run table above. For example, `01_reproduce.py` reads the `--config` argument and calls `backtest_overfitting.main.reproduce`. |
| `src/backtest_overfitting/` | The study implementations. `get_real_data.py` downloads and reads WRDS prices, and `cscv.py` scores the trading rules for both simulated and historical markets. |
| `src/ras/` | The RAS calculation, its comparison with PBO, and the simulated extension figures. |
| `report/` | The submitted PowerPoint and its reference tables and figure. The deck checker compares these with a fresh build. |
| `results/` | Generated replication and extension tables and figures. Each build writes here. |
| `data/` | Local source prices and processed strategy panels, including the licensed WRDS data. Git ignores this directory. |
| `configs/`, `tests/`, `notebooks/` | Study settings, automated checks and exploratory notebooks, respectively. |

## 5. Replication results

The demo uses seed 42, 1,000 observations, and 10 blocks, giving 252 CSCV
splits per scenario. OOS denotes out of sample. The paper values refer to
the two seasonal trading examples in Section 6. [Bailey et al., Section 6](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf#page=25)

| CSCV result | Paper, no signal | Replication, no signal | Paper, seasonal | Replication, seasonal |
| --- | --- | --- | --- | --- |
| PBO | 55% | 70.24% (+15.24 pp) | 13% | 5.16% (−7.84 pp) |
| Negative OOS Sharpe | ≈53% | 68.25% | 13% | 5.56% |
| IS-to-OOS Sharpe regression slope | Degradation plot (Fig. 7) | −0.672 | Degradation plot (Fig. 11) | −0.636 |
| Dominance versus overall OOS distribution | Absent (Fig. 9) | Neither order | Reported (Fig. 13) | Second order only |

The seed-42 run reproduces the lower PBO and loss frequency for the seasonal
signal. The seed and CSCV settings behind the paper figures are unverified.

Section 6 describes adding drift to the first five observations of each month.
We follow the authors' companion code, which samples prices Monday through
Thursday and includes Fridays when counting weekdays for the seasonal rule.
As a result, four or five observations per month receive the drift in our demo.
The sensitivity sweep uses the same calendar throughout, so the effect of this
convention on the PBO gaps remains unmeasured. [Paper, Section 6](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf#page=26) · [Companion code](https://www.quantresearch.org/CSCV_3.py.txt)

Example 2 reproduces only part of the paper's dominance result. The seasonal
winner CDF exceeds the pooled CDF by up to 0.43 percentage points near OOS
Sharpe 2.16, which rules out first-order dominance. The integral of the pooled
CDF minus the winner CDF supports second-order dominance. Both orders fail
against the split-mean benchmark used in the paper's formal criterion. The
pooled benchmark uses every eligible OOS strategy Sharpe across all splits.
The split-mean benchmark uses one average OOS Sharpe per split. [Section 3.3](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf#page=18) · [Figure 13](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf#page=33)

## 6. PBO sensitivity across seeds and block counts

`make sensitivity` uses seeds 0–19 and (S) values of 4, 8, and 10. The two
scenarios share random shocks within each seed. Each block count uses the
same 1,000 observations for that scenario and seed. All runs had 7,600
eligible strategies. The table gives the mean and observed range of the 20
seed-level estimates in each scenario.

| Blocks | Splits per seed | No-signal PBO mean (range) | Seasonal PBO mean (range) | Seeds with lower seasonal PBO |
| --- | --- | --- | --- | --- |
| 4 | 6 | 57.50% (0–100%) | 10.00% (0–50%) | 19 of 20 |
| 8 | 70 | 50.57% (14.29–90.00%) | 11.07% (0–50%) | 18 of 20 |
| 10 | 252 | 50.87% (17.46–80.16%) | 10.73% (0–46.03%) | 18 of 20 |

At 10 blocks, the mean gaps from the paper are −4.13 percentage points
without a signal and −2.27 with seasonality. Both paper estimates fall within
the observed seed ranges. Moving from 8 to 10 blocks changes each mean by less
than half a percentage point. At four blocks, each split accounts for one
sixth of a seed's PBO estimate.

The sweep writes individual estimates to `results/replication/pbo_sensitivity.csv`
and grouped counts, means, standard deviations, and ranges to
`results/replication/pbo_sensitivity_summary.csv`.

## 7. Results map

The primary replication directory is `results/replication/demo_experiment/seed_42/`. Extension tables and figures are generated in `results/extension/tables/` and `results/extension/figures/`. The two notebooks explore the results after the command-line build.

| Deck evidence | Producing script | Output and how to read it |
| --- | --- | --- |
| Slides 2–4. Published values, CSCV settings and replication headline table | Paper Section 6 and `01_reproduce.py` | The table in README section 5 transcribes the paper. For each simulated scenario, `tables/<scenario>/sharpe/summary.csv` gives PBO, negative OOS Sharpe and the regression slope. `cscv.parquet` contains the 252 splits. `experiment.json` records the calendar, blocks and seed. |
| Slides 4–5. Replication exhibits and dominance gap | `01_reproduce.py` | Replication `figures/<scenario>_{backtest,degradation,logits,dominance}.png` and `figures/comparison.{png,pdf}`. The scenario tables include `performance.parquet`, `eligibility.parquet`, `dominance.parquet` and the `validation_*.parquet` diagnostics. `tables/pooled_dominance_summary.csv` and `tables/<scenario>_pooled_dominance.parquet` give the pooled tests and CDFs. |
| Slide 5. Seed ranges and block-count sensitivity | `03_compare_ras_pbo.py` or `02_pbo_sensitivity.py` | `results/replication/pbo_sensitivity.csv` and `pbo_sensitivity_summary.csv` give individual estimates and grouped ranges. Pair seeds before counting improvements. |
| Slides 6–7. Same-data extension and winning Sharpe figure | `03_compare_ras_pbo.py` | Extension `ras_pbo_by_seed.csv`, `ras_pbo_seed_comparison.png` and `ras_winning_sharpe.png`. Use 10 blocks and seeds 0–19 for the chart. Average each market’s best raw and adjusted Sharpe after selecting its winner. The separate replication seed appears in the CSV. |
| Slides 8 and 11. Historical PBO, dates and two simulated control lines | `03_compare_ras_pbo.py` and `05_sp500_pbo_windows.py` | `simulated_pbo_by_window.csv` contains each seed and scenario. Average PBO by `T,scenario`. Join by `T` to `sp500_pbo_by_window.csv` for index PBO, date ranges and split counts. `sp500_sample.csv` accounts for calibration and unused dates. |
| Matched 1,000-session index comparison by block count | `04_compare_sp500_pbo.py` | `sp500_pbo_comparison.csv` compares historical PBO against each simulated distribution. The generated `sp500_splits/` directory also holds the split-level Parquet files from scripts 04 and 05. |
| Slides 9–10. S&P 500 Sharpe bounds and conclusion | `05_sp500_pbo_windows.py` | `sp500_ras_by_window.csv` gives each window’s best raw Sharpe, penalty, best adjusted bound and count of positive bounds. Read alongside the PBO table for the same window. |
| Slide 12. Search size and incremental penalty | `03_compare_ras_pbo.py` | `ras_search_size.csv` gives both scenarios for the replication seed. Read the seasonal rows for the 100-rule and 7,600-rule searches. Subtract unrounded values before rounding differences for display. |
| Slides 13–14. Four-block CSCV example and worked PBO | `04_compare_sp500_pbo.py` | `sp500_splits/cscv_S4.parquet` gives the six held-out ranks in `split_id` order. A through D label consecutive blocks. The `S=4` row in `sp500_pbo_comparison.csv` gives the below-median count and PBO for those splits. |
| Slides 15–16. RAS sign draws and the longest index window | `05_sp500_pbo_windows.py` | `configs/config.yaml` sets the draw count and confidence parameter. In `sp500_ras_by_window.csv`, twice the reported complexity gives the search penalty. The rest of the total penalty is the sampling allowance. Compare the bound with PBO in the matching row of `sp500_pbo_by_window.csv`. |

For Q&A, start with the individual split tables for a PBO question and the window or seed tables for a RAS question. [Replication walkthrough](notebooks/walkthrough.ipynb) · [RAS comparison notebook](notebooks/ras_pbo_comparison.ipynb)
