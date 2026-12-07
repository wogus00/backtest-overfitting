import unittest

import numpy as np
import pandas as pd

from backtest_overfitting.cscv import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from ras.core import ras_sharpe
from ras.pbo_comparison import compare_pbo_and_ras, prepare_pbo_data_for_ras


class MatchedComparisonTests(unittest.TestCase):
    def test_ras_uses_one_sign_per_date_and_the_stated_penalty(self):
        panel = pd.DataFrame([[1., np.nan], [-2., 1.], [0., 3.], [1., -1.]])
        X = prepare_pbo_data_for_ras(panel)
        recorded = panel.fillna(0).to_numpy()
        np.testing.assert_allclose(X, recorded / recorded.std(axis=0, ddof=1))
        draws, delta, seed = 12, .1, 7
        signs = np.random.default_rng(seed).choice([-1., 1.], size=(draws, len(X)))
        complexity = np.mean([max(np.mean(sign * x) for x in X.T) for sign in signs])
        sampling = 3 * np.sqrt(2 * np.log(2 / delta) / len(X))
        sampling += np.sqrt(2 * np.log(2 * X.shape[1] / delta) / len(X))
        result = ras_sharpe(X, B=draws, delta=delta, seed=seed)
        self.assertAlmostEqual(result["rademacher_complexity"], complexity)
        self.assertAlmostEqual(result["haircut"], 2 * complexity + sampling)
        np.testing.assert_allclose(result["lower_bound"], X.mean(axis=0) - result["haircut"])
        for kwargs in ({"B": 0}, {"delta": 1}, {"delta": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ras_sharpe(X, **kwargs)

    def test_ras_uses_the_eligible_strategy_ids_for_each_block_count(self):
        pnl = pd.DataFrame({
            "a": np.tile([0., 1., -1., 2.], 4),
            "sparse": np.tile([8., 9., 8., 10., np.nan, np.nan, np.nan, np.nan], 2),
            "b": np.tile([.8, -.3, 1.2, -1.4], 4),
        }, index=pd.date_range("2000-01-03", periods=16))

        # The sparse rule is active in each half, but absent in two quarters.
        rows = compare_pbo_and_ras(pnl, (2, 4), B=32)
        self.assertEqual([row["S"] for row in rows], [2, 4])
        for row, ids in zip(rows, (["a", "sparse", "b"], ["a", "b"])):
            with self.subTest(blocks=row["S"]):
                self.assertEqual(row["n_strategies"], len(ids))
                self.assertEqual(row["T"], len(pnl))
                eligible = pnl[ids]
                splits = run_cscv(eligible, S=row["S"])
                self.assertEqual(row["n_splits"], len(splits))
                self.assertEqual(row["pbo"], compute_pbo(splits))
                ras = ras_sharpe(prepare_pbo_data_for_ras(eligible), B=32)
                self.assertAlmostEqual(row["best_adjusted_bound"], ras["lower_bound"].max())
