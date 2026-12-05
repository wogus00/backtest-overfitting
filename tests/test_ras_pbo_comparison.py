import unittest

import numpy as np
import pandas as pd

from backtest_overfitting.main import run_cscv
from backtest_overfitting.overfit_statistics import compute_pbo
from ras.core import ras_sharpe
from ras.pbo_comparison import compare_pbo_and_ras, prepare_pbo_data_for_ras


class MatchedComparisonTests(unittest.TestCase):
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
