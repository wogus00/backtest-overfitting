from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from backtest_overfitting.paths import ROOT


class SensitivityTests(unittest.TestCase):
    def test_sweep_reports_each_seed_scenario_and_block_count(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "sensitivity.csv"
            run = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "02_pbo_sensitivity.py"),
                 "--seeds", "0", "1", "--blocks", "2", "4", "--n-days", "100",
                 "--output", str(output)],
                capture_output=True, text=True, cwd=ROOT,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            estimates = pd.read_csv(output)
            summary = pd.read_csv(output.with_name("sensitivity_summary.csv"))

        expected = {(seed, scenario, blocks) for seed in (0, 1)
                    for scenario in ("no_signal", "seasonal") for blocks in (2, 4)}
        self.assertEqual(len(estimates), len(expected))
        self.assertEqual(set(estimates[["seed", "scenario", "S"]].itertuples(index=False, name=None)), expected)
        self.assertTrue(estimates["n_splits"].eq(estimates["S"].map({2: 2, 4: 6})).all())
        self.assertTrue(estimates["pbo"].between(0, 1).all())

        means = estimates.groupby(["S", "scenario"])["pbo"].mean()
        self.assertTrue(summary["n_seeds"].eq(2).all())
        pd.testing.assert_series_equal(
            summary.set_index(["S", "scenario"])["mean_pbo"], means, check_names=False,
        )
