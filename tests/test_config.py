from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from backtest_overfitting import main as replication
from backtest_overfitting.config import load_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.filename = Path(self.directory.name) / "config.yaml"
        self.config = dict(experiment="configured_run", seed=7, blocks=4, n_days=80)

    def write_config(self, config):
        self.filename.write_text(yaml.safe_dump(config))

    def test_runner_passes_config_and_plots_only_after_success(self):
        self.write_config(self.config)
        for error in (None, RuntimeError("failed experiment")):
            with self.subTest(error=error), \
                    patch.object(replication, "main", side_effect=error) as run, \
                    patch.object(replication, "plot_experiment") as plot:
                if error:
                    with self.assertRaisesRegex(RuntimeError, "failed experiment"):
                        replication.reproduce(self.filename)
                    plot.assert_not_called()
                else:
                    replication.reproduce(self.filename)
                    plot.assert_called_once_with("configured_run", 7, metric="sharpe")
                run.assert_called_once_with(experiment_name="configured_run", base_seed=7,
                                            S=4, n_days=80, n_times=1, metric="sharpe")

    def test_sortino_is_used_for_both_replication_and_figures(self):
        self.write_config(self.config)
        with patch.object(replication, "main") as run, patch.object(replication, "plot_experiment") as plot:
            replication.reproduce(self.filename, metric="sortino")
        self.assertEqual(run.call_args.kwargs["metric"], "sortino")
        plot.assert_called_once_with("configured_run", 7, metric="sortino")

    def test_invalid_settings_fail_before_running(self):
        invalid = [None, [], {}, {**self.config, "typo": 1}]
        for key, values in {
            "experiment": ["", "../escape", "/absolute", 42],
            "seed": [True, "7", 1.5],
            "blocks": [True, 0, 3, "4"],
            "n_days": [False, 0, 2, 81, "80"],
        }.items():
            invalid.extend({**self.config, key: value} for value in values)
        with patch.object(replication, "main") as run:
            for config in invalid:
                with self.subTest(config=config):
                    self.write_config(config)
                    with self.assertRaises(ValueError):
                        replication.reproduce(self.filename)
            run.assert_not_called()

    def test_extension_rejects_incompatible_windows_and_invalid_ras_settings(self):
        config = load_config()
        for key, bad in (("windows", [1000, 2001]), ("block_counts", [4, 8]),
                         ("market_seeds", [1, 1]), ("delta", 0), ("sign_draws", True),
                         ("wrds_end", "1999-12-31")):
            with self.subTest(key=key):
                self.write_config({**config, "extension": {**config["extension"], key: bad}})
                with self.assertRaises(ValueError):
                    load_config(self.filename)

