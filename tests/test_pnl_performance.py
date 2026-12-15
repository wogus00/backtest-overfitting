"""Checks for full-sample and split-level ratios on calendar-aligned P&L."""
import unittest

import numpy as np
import pandas as pd

from backtest_overfitting.cscv import compute_relative_rank, generate_combinations, run_cscv
from backtest_overfitting.performance_metrics import (
    calendar_day_weights, column_pnl_sharpe_ratios, column_pnl_sortino_ratios,
    pnl_sharpe_ratio, pnl_sortino_ratio,
)
from backtest_overfitting.main import measure_performance


class PnLPerformanceTests(unittest.TestCase):
    def test_splits_preserve_original_ids_and_add_recorded_pnl_after_filtering(self):
        pnl = pd.DataFrame({
            11: np.zeros(8),
            20: [0., 1., 2., np.nan, 0., -2., -3., np.nan],
            42: [0., -1., -2., np.nan, 0., 2., 3., np.nan],
        }, index=pd.date_range("2020-01-01", periods=8))

        splits = run_cscv(pnl, S=2)
        eligibility = splits.attrs["eligibility"].set_index("strategy_id")
        self.assertEqual(eligibility.eligible.to_dict(), {11: False, 20: True, 42: True})
        self.assertEqual(splits.selected_idx.tolist(), [1, 2])
        self.assertEqual(splits.strategy_id.tolist(), [20, 42])
        self.assertEqual(splits.oos_recorded_observations.tolist(), [3, 3])
        self.assertEqual(splits.oos_total_pnl.tolist(), [-5., -3.])

    def test_block_scores_reproduce_direct_split_scoring_with_missing_values_and_ties(self):
        rng = np.random.default_rng(5)
        data = rng.normal(size=(60, 6))
        data[::3, 0] = np.nan
        data[:, 1] = data[:, 0]
        frame = pd.DataFrame(data, index=pd.bdate_range("2001-01-01", periods=len(data)))
        blocks = np.split(np.arange(len(data)), 6)
        days = calendar_day_weights(frame.index)
        for metric, score in (("sharpe", column_pnl_sharpe_ratios), ("sortino", column_pnl_sortino_ratios)):
            actual = run_cscv(frame, S=6, metric=metric)
            for row, (train, test) in zip(actual.itertuples(), generate_combinations(6)):
                training, held_out = [np.concatenate([blocks[i] for i in half]) for half in (train, test)]
                ins = score(data[training], days[training].sum())
                out = score(data[held_out], days[held_out].sum())
                selected = np.argmax(ins)
                self.assertEqual(row.selected_idx, selected)
                self.assertEqual(row.relative_rank, compute_relative_rank(out, selected)[1])
                np.testing.assert_allclose([row.performance_is, row.performance_oos, row.benchmark_oos],
                                           [ins[selected], out[selected], out.mean()], atol=1e-12)

    def test_sortino_uses_zero_target_and_all_recorded_observations(self):
        dates = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06",
                                "2020-01-07", "2020-01-09", "2020-01-11"])
        pnl = pd.DataFrame({7: [np.nan, 0., 1., -1., 2., np.nan]}, index=dates)
        # Mean and root mean squared downside both equal 0.5.
        expected = np.sqrt(4 * 365.25 / 11)
        self.assertAlmostEqual(pnl_sortino_ratio(pnl[7], dates[0], dates[-1]), expected)
        result = measure_performance(pnl, pd.DataFrame({"strategy_id": [7]}), metric="sortino")
        self.assertEqual(result.columns.tolist(), ["strategy_id", "sortino"])
        self.assertAlmostEqual(result.sortino.iloc[0], expected)
        for values in ([0., 1., 2.], [0., 0., 0.], [-1., 1., np.nan], []):
            self.assertTrue(np.isnan(pnl_sortino_ratio(values, dates[0], dates[-1])))
        with self.assertRaises(ValueError):
            pnl_sortino_ratio([-1., 0., np.inf], dates[0], dates[-1])
        with self.assertRaisesRegex(ValueError, "metric"):
            run_cscv(pnl, S=2, metric="unknown")

    def test_sortino_selects_by_downside_and_requires_losses_in_every_half(self):
        steady, skewed = [-1., 2., 2., 2.], [-1., 0., 0., 10.]
        pnl = pd.DataFrame({
            11: [0., 1., 2., 3.] + steady,
            20: steady + skewed,
            42: skewed + steady,
            55: [-1.] * 8,
        }, index=pd.date_range("2020-01-01", periods=8))
        splits = run_cscv(pnl, S=2, metric="sortino")
        eligibility = splits.attrs["eligibility"].set_index("strategy_id")
        self.assertEqual(eligibility.eligible.to_dict(), {11: False, 20: True, 42: True, 55: True})
        self.assertEqual(splits.strategy_id.tolist(), [42, 20])
        self.assertEqual(splits.relative_rank.tolist(), [.5, .5])
        np.testing.assert_allclose(splits.performance_is, 4.5 * np.sqrt(365.25))
        np.testing.assert_allclose(splits.performance_oos, 2.5 * np.sqrt(365.25))
        self.assertEqual(run_cscv(pnl[[20, 42]], S=2).strategy_id.tolist(), [20, 42])
        with self.assertRaisesRegex(ValueError, "Sortino"):
            run_cscv(pnl[[11, 55]], S=2, metric="sortino")

    def test_recorded_zero_population_std_and_inclusive_calendar_duration(self):
        # Four P&Ls in an 11-day window give a mean of 0.5 and population variance of 1.25.
        pnl = pd.Series([np.nan, 0., 1., -1., 2., np.nan],
                        index=pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06",
                                              "2020-01-07", "2020-01-09", "2020-01-11"]))
        expected = .5 / np.sqrt(1.25) * np.sqrt(4 * 365.25 / 11)
        result = pnl_sharpe_ratio(pnl, pnl.index[0], pnl.index[-1])
        self.assertAlmostEqual(result, expected)
        # The recorded zero counts toward the sample size. The two NaNs do not.
        self.assertNotAlmostEqual(result, pnl_sharpe_ratio(pnl.fillna(0.), pnl.index[0], pnl.index[-1]))
        self.assertNotAlmostEqual(result, pnl_sharpe_ratio(pnl[pnl != 0], pnl.index[0], pnl.index[-1]))


    def test_undefined_scores_and_invalid_values_are_explicit(self):
        for values in ([], [np.nan], [0., 1.], [np.nan, 0., 1.], [0., 0., 0.], [2., 2., 2.]):
            with self.subTest(values=values):
                self.assertTrue(np.isnan(pnl_sharpe_ratio(values, "2020-01-01", "2020-01-10")))
        for values in ([np.inf], [-np.inf], [0., 1., np.inf]):
            with self.assertRaises(ValueError):
                pnl_sharpe_ratio(values, "2020-01-01", "2020-01-10")
        for start, end in ((pd.NaT, "2020-01-10"), ("2020-01-01", pd.NaT),
                           ("2020-01-10", "2020-01-01")):
            with self.assertRaises(ValueError):
                pnl_sharpe_ratio([0., 1., 2.], start, end)

    def test_batch_and_main_use_one_full_window_for_every_strategy(self):
        dates = pd.date_range("2020-01-01", periods=10)
        pnl = pd.DataFrame({7: [np.nan, 0., 1., -1., 2.] + [np.nan] * 5,
                            42: [np.nan] * 4 + [0., 2., -2., 4.] + [np.nan] * 2}, index=dates)
        configurations = pd.DataFrame({"strategy_id": [7, 42], "entry_day": [3, 4]})
        result = measure_performance(pnl, configurations)
        expected = .5 / np.sqrt(1.25) * np.sqrt(4 * 365.25 / 10)
        np.testing.assert_allclose(result.sharpe, [expected, expected])
        self.assertEqual(result.strategy_id.tolist(), [7, 42])
        self.assertEqual(result.entry_day.tolist(), [3, 4])
        self.assertEqual(result.columns.tolist(), ["strategy_id", "sharpe", "entry_day"])


if __name__ == "__main__":
    unittest.main()
