"""Settings shared by the paired replication and the matched extension."""
from datetime import date
from pathlib import Path
import re

import yaml
from .paths import CONFIG


def load_config(filename=CONFIG):
    with Path(filename).open() as file:
        config = yaml.safe_load(file)
    keys = {"experiment", "seed", "blocks", "n_days"}
    if not isinstance(config, dict) or set(config) - {"extension"} != keys:
        raise ValueError("Expected experiment, seed, blocks, n_days and optional extension.")
    if not isinstance(config["experiment"], str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", config["experiment"]):
        raise ValueError("experiment must be a name using letters, digits, underscores or hyphens.")
    for key in ("seed", "blocks", "n_days"):
        if type(config[key]) is not int:
            raise ValueError(f"{key} must be an integer.")
    blocks, days = config["blocks"], config["n_days"]
    if blocks < 2 or blocks % 2:
        raise ValueError("blocks must be an even integer of at least 2.")
    if days < blocks or days % blocks:
        raise ValueError("n_days must be at least blocks and exactly divisible by blocks.")
    if "extension" in config:
        _validate_extension(config["extension"], days, blocks)
    return config


def _validate_extension(study, days, blocks):
    required = {"market_seeds", "block_counts", "windows", "calibration_days",
                "wrds_start", "wrds_end", "sign_draws", "sign_seed", "delta", "search_subset"}
    if not isinstance(study, dict) or set(study) != required:
        raise ValueError(f"Expected extension settings: {sorted(required)}.")
    for key in ("market_seeds", "block_counts", "windows"):
        values = study[key]
        if (not isinstance(values, list) or not values or any(type(v) is not int for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} must contain distinct integers.")
    if blocks not in study["block_counts"] or any(
            s < 2 or s % 2 or days % s for s in study["block_counts"]):
        raise ValueError("block_counts must include blocks and contain even divisors of n_days.")
    windows = study["windows"]
    if windows[0] != days or windows != sorted(windows) or any(t % blocks for t in windows):
        raise ValueError("windows must start at n_days, increase, and divide evenly into blocks.")
    for key, minimum in (("calibration_days", 2), ("sign_draws", 1),
                         ("sign_seed", 0), ("search_subset", 2)):
        if type(study[key]) is not int or study[key] < minimum:
            raise ValueError(f"{key} must be an integer of at least {minimum}.")
    if type(study["delta"]) not in (int, float) or not 0 < study["delta"] < 1:
        raise ValueError("delta must be between zero and one.")
    try:
        first, last = (date.fromisoformat(study[k]) for k in ("wrds_start", "wrds_end"))
    except (TypeError, ValueError) as error:
        raise ValueError("WRDS dates must be quoted ISO dates (YYYY-MM-DD).") from error
    if first >= last:
        raise ValueError("wrds_start must precede wrds_end.")
