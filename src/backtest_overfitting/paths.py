"""Paths for the study configuration, data and results."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results" / "replication"
EXTENSION_DIR = ROOT / "results" / "extension"
CONFIG = ROOT / "configs" / "config.yaml"
WRDS_CSV = DATA_DIR / "raw" / "sp500" / "sp500_wrds.csv"


def data_dir(experiment, seed):
    return DATA_DIR / "raw" / experiment / f"seed_{seed}"


def processed_dir(experiment, seed):
    return DATA_DIR / "processed" / experiment / f"seed_{seed}"


def result_dir(experiment, seed):
    return RESULT_DIR / experiment / f"seed_{seed}"


def tables_dir(experiment, seed):
    return result_dir(experiment, seed) / "tables"


def figures_dir(experiment, seed):
    return result_dir(experiment, seed) / "figures"
