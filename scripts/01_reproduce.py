"""Run the configured paired experiment and render its figures."""
import argparse

from backtest_overfitting import paths
from backtest_overfitting.main import reproduce


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=paths.CONFIG)
    reproduce(parser.parse_args().config)
