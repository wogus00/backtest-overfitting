# Backtest Overfitting

## 1. Introduction

Backtest overfitting occurs when a strategy performs well on historical
data because it fits noise rather than a persistent pattern. Testing many
strategy configurations increases the chance of selecting such a strategy.

This project explores backtest overfitting using two simulated scenarios:
a random walk without a signal and a price series with a seasonal signal.
It follows the experiments described in
[*The Probability of Backtest Overfitting*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)
by Bailey et al.

The Rademacher Anti-Serum (RAS) extension compares PBO and adjusted Sharpe
on the same simulated strategies for seeds 0–19 and the seed-42 replication.
Run `python scripts/03_compare_ras_pbo.py` from the repository root after
installing the project. [Comparison notebook](notebooks/ras_pbo_comparison.ipynb) · [Seed-level results](report/ras_pbo_by_seed.csv)

## 2. Probability of Backtest Overfitting (PBO)

PBO measures how often the best-performing strategy in the training sample
ranks below the median strategy in the testing sample.

A higher PBO suggests that selecting a strategy based on its backtest
performance is less reliable. A lower PBO indicates more consistent
performance across training and testing samples, but does not guarantee
future profitability.

## 3. Combinatorially Symmetric Cross-Validation (CSCV)

CSCV evaluates strategy selection across many train/test combinations:

1. Divide the observations into an even number of blocks.
2. Use half the blocks for training and the remainder for testing.
3. Select the strategy with the highest training Sharpe ratio.
4. Evaluate its performance and rank in the testing sample.
5. Repeat for every combination.

The experiment reports PBO, performance degradation, the frequency of
negative testing Sharpe ratios, and comparisons of testing performance
distributions.

## 4. Reproduction

Create and activate a Python environment from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

| Step | Command | Entry point |
| --- | --- | --- |
| Reproduce the paired demo and figures | `make reproduce` | `scripts/01_reproduce.py` |
| Measure PBO across seeds and block counts | `make sensitivity` | `scripts/02_pbo_sensitivity.py` |

Make uses `python3` from the active environment. Set `BACKTEST_PYTHON` on the
make command line to choose a different interpreter. Both numbered scripts
accept `--help` when invoked with Python. Run the tests with
`python -m unittest discover -s tests`.

The demo reads the following settings from `configs/config.yaml`.

```yaml
experiment: demo_experiment
seed: 42
blocks: 10
n_days: 1000
```

The number of blocks must be even and divide the observation count.
The demo generates simulated prices in `data/raw/`, strategy configurations
and P&L in `data/processed/`, and tables, figures, and experiment metadata in
`results/replication/demo_experiment/seed_42/`. Git ignores these generated
directories. Run `make reproduce` with the demo settings before opening the
walkthrough in the project's Jupyter kernel. [Walkthrough](notebooks/walkthrough.ipynb)

With the WRDS S&P 500 CSV in `data/raw/sp500/sp500_wrds.csv`, run
`python scripts/04_compare_sp500_pbo.py` for the historical comparison.
The first 252 daily index changes set the stop-loss scale. The next 1,000
trading sessions supply the P&L for the simulation's strategy grid. The
script saves the matched panel in `data/processed/sp500/returns/`, the
CSCV splits in `results/replication/sp500/matched/`, and a comparison with
the 20 simulated markets per scenario. [PBO comparison](report/sp500_pbo_comparison.csv)

Run `python scripts/05_sp500_pbo_windows.py` to measure PBO and RAS on
expanding S&P 500 windows with the same rules, start date and ten CSCV blocks.
RAS uses the same sign draws and confidence setting as the simulated comparison. To
reproduce the synthetic controls at a given length, use the existing sweep,
for example `python scripts/02_pbo_sensitivity.py --blocks 10 --n-days 6280 --output results/replication/pbo_t6280.csv`.
[Historical PBO](report/sp500_pbo_by_window.csv) · [Historical RAS](report/sp500_ras_by_window.csv) · [Simulated PBO](report/simulated_pbo_by_window.csv)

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
