"""Section 4 checks on CSCV splits, rank resolution and PBO estimates."""
from math import comb

import numpy as np
import pandas as pd

from .cscv import DEFAULT_BLOCKS, generate_combinations, split_blocks


def create_time_blocks(strategy_matrix, S=DEFAULT_BLOCKS):
    """Return the row indices for each of S equal, contiguous blocks."""
    row_indices = np.arange(len(strategy_matrix))[:, None]
    return [block[:, 0] for block in split_blocks(row_indices, S)]


def generate_cscv_combinations(blocks):
    """Return training and test row indices in date order for every split."""
    S = len(blocks)
    splits = []
    for is_blocks, oos_blocks in generate_combinations(S):
        is_indices = np.sort(np.concatenate([blocks[i] for i in is_blocks]))
        oos_indices = np.sort(np.concatenate([blocks[i] for i in oos_blocks]))
        splits.append((is_indices, oos_indices))
    return splits


def validate_effect_of_S(strategy_matrix, S_values=None):
    """Report block sizes and split counts for each S without estimating PBO.

    CSCV splits share observations, so the paper's binomial standard error
    bound serves only as a rough guide.
    """
    if S_values is None:
        S_values = [s for s in [4, 6, 8, 10, 12, 16, 20]
                    if s <= len(strategy_matrix) and len(strategy_matrix) % s == 0]

    T = len(strategy_matrix)
    results = []
    for S in S_values:
        blocks = create_time_blocks(strategy_matrix, S=S)
        n_combinations = comb(S, S // 2)
        block_sizes = [len(block) for block in blocks]
        results.append({
            "S": S,
            "T": T,
            "min_block_size": min(block_sizes),
            "max_block_size": max(block_sizes),
            "n_combinations": n_combinations,
            "is_observations": T // 2,
            "oos_observations": T // 2,
            "paper_binomial_se_upper_bound": np.sqrt(0.25 / n_combinations),
        })

    return pd.DataFrame(results)


def validate_effect_of_N(strategy_matrix, N_values=None):
    """Compute theoretical OOS rank spacing and logit limits assuming no ties."""
    total_strategies = strategy_matrix.shape[1]
    if total_strategies < 2:
        raise ValueError("At least two strategies are required.")
    if N_values is None:
        N_values = sorted({n for n in [10, 50, 100, 500, 1000, total_strategies]
                           if 2 <= n <= total_strategies})

    results = []
    for N in N_values:
        if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or N < 2 or N > total_strategies:
            raise ValueError(
                f"N must be an integer between 2 and {total_strategies}"
            )

        subset = strategy_matrix.iloc[:, :N]
        # Dividing by N + 1 keeps both extreme ranks strictly inside (0, 1).
        rank_resolution = 1 / (N + 1)
        relative_ranks = np.arange(1, N + 1) / (N + 1)
        logits = np.log(relative_ranks / (1 - relative_ranks))
        results.append({
            "N": N,
            "columns": subset.shape[1],
            "rank_resolution": rank_resolution,
            "min_logit": logits.min(),
            "max_logit": logits.max(),
            "unique_logit_values": len(np.unique(logits))
        })

    return pd.DataFrame(results)


def validate_temporal_dependence(strategy_matrix, S=DEFAULT_BLOCKS):
    """Check row order, coverage and symmetry in each CSCV split.

    Gaps mark nonadjacent blocks. Row indices alone cannot tell us how
    much serial dependence survives the split.
    """
    blocks = create_time_blocks(strategy_matrix, S=S)
    splits = generate_cscv_combinations(blocks)
    training_sets = {is_idx.tobytes() for is_idx, _ in splits}

    results = []
    for split_id, (is_idx, oos_idx) in enumerate(splits):
        is_ordered = np.all(np.diff(is_idx) > 0)
        oos_ordered = np.all(np.diff(oos_idx) > 0)
        is_gaps = np.sum(np.diff(is_idx) > 1)
        oos_gaps = np.sum(np.diff(oos_idx) > 1)
        no_overlap = len(np.intersect1d(is_idx, oos_idx)) == 0
        complete_split = np.array_equal(np.sort(np.r_[is_idx, oos_idx]), np.arange(len(strategy_matrix)))

        results.append({
            "split": split_id,
            "is_chronological": is_ordered,
            "oos_chronological": oos_ordered,
            "is_boundary_gaps": int(is_gaps),
            "oos_boundary_gaps": int(oos_gaps),
            "no_overlap": no_overlap,
            "complete_split": complete_split,
            "equal_sample_size": len(is_idx) == len(oos_idx),
            "oos_reused_as_is": oos_idx.tobytes() in training_sets,
        })

    return pd.DataFrame(results)


def validate_pbo_accuracy(estimated_pbo, reference_pbo):
    """Return bias, MAE and RMSE for PBO estimates paired with independent references."""
    estimated = np.asarray(estimated_pbo, dtype=float)
    reference = np.asarray(reference_pbo, dtype=float)

    if estimated.shape != reference.shape:
        raise ValueError("The arrays must have the same shape.")

    if estimated.size == 0:
        raise ValueError("At least one comparison is required.")

    if not np.isfinite(estimated).all() or not np.isfinite(reference).all():
        raise ValueError("PBO values must be finite.")

    if np.any((estimated < 0) | (estimated > 1)):
        raise ValueError("Estimated PBO must be between 0 and 1.")

    if np.any((reference < 0) | (reference > 1)):
        raise ValueError("Reference PBO must be between 0 and 1.")

    errors = estimated - reference
    bias = np.mean(errors)
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))

    return {
        "bias": float(bias),
        "mae": float(mae),
        "rmse": float(rmse),
        "n_scenarios": int(estimated.size)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Section 4 structural diagnostics, not PBO accuracy tests.")
    parser.add_argument("returns", help="Path to a saved strategy-return Parquet matrix")
    parser.add_argument("--S", type=int, default=DEFAULT_BLOCKS)
    args = parser.parse_args()
    matrix = pd.read_parquet(args.returns)
    print("Effect of S (theoretical):")
    print(validate_effect_of_S(matrix).to_string(index=False))
    print("Effect of N (theoretical, no ties):")
    print(validate_effect_of_N(matrix).to_string(index=False))
    print("Chronology and symmetry:")
    print(validate_temporal_dependence(matrix, S=args.S).to_string(index=False, max_rows=10))
