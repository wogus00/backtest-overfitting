"""Run the configured paired experiment and render its figures."""
import argparse

from backtest_overfitting import paths
from backtest_overfitting.main import reproduce
from backtest_overfitting.performance_metrics import METRICS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=paths.CONFIG)
    parser.add_argument("--metric", choices=METRICS, default="sharpe")
    args = parser.parse_args()
    reproduce(args.config, metric=args.metric)
