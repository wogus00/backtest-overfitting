"""Combinatorially symmetric cross-validation of dated strategy P&L."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from tqdm import tqdm

from .performance_metrics import annualized_ratios, calendar_day_weights, column_pnl_ratios, pnl_moments


DEFAULT_BLOCKS = 10


def split_blocks(M, S=DEFAULT_BLOCKS):
    """Divide a T x N matrix into S equally sized time blocks."""
    M = np.asarray(M)
    if M.ndim != 2 or M.shape[1] == 0:
        raise ValueError("M must be a T x N matrix with at least one column.")
    if isinstance(S, (bool, np.bool_)) or not isinstance(S, (int, np.integer)) or S < 2 or S % 2:
        raise ValueError("S must be an even integer >= 2.")
    T = len(M)
    if T < S or T % S:
        raise ValueError("T must be divisible by S, with no empty blocks.")
    return list(np.split(M, S, axis=0))


def generate_combinations(S=DEFAULT_BLOCKS):
    """Pair each set of S/2 training blocks with the remaining test blocks."""
    blocks = range(S)
    return [(train, [i for i in blocks if i not in train])
            for train in combinations(blocks, S // 2)]


def compute_relative_rank(out_of_sample_performance, selected_idx):
    """Rank the training winner on held-out scores, averaging ties."""
    out_of_sample_performance = np.asarray(out_of_sample_performance, dtype=float)
    if (out_of_sample_performance.ndim != 1 or out_of_sample_performance.size < 2
            or not np.isfinite(out_of_sample_performance).all()):
        raise ValueError("OOS scores must be a finite vector with at least two strategies.")

    ranks = rankdata(out_of_sample_performance, method="average")
    out_of_sample_rank = float(ranks[selected_idx])
    N = len(out_of_sample_performance)
    relative_rank = out_of_sample_rank / (N + 1)

    return out_of_sample_rank, relative_rank


def compute_logit(relative_rank):
    if not 0 < relative_rank < 1:
        raise ValueError("Relative rank must be strictly between zero and one.")
    return float(np.log(relative_rank / (1 - relative_rank)))


def _half_scores(moments, indices, days, metric):
    count, mean, squared = (part[list(indices)] for part in moments)
    n = count.sum(axis=0)
    half_mean = (count * mean).sum(axis=0) / n
    # Sharpe centers each half on its own mean. Sortino's zero target is fixed.
    if metric == "sharpe":
        squared = squared + count * (mean - half_mean) ** 2
    return annualized_ratios(n, half_mean, squared.sum(axis=0), days)


def _rescore_ties(scores, target, blocks, indices, days, metric):
    # Direct scoring preserves the original summation order for near-tied ranks.
    close = np.flatnonzero(np.isclose(scores, target, rtol=1e-10, atol=1e-12))
    sample = np.vstack([blocks[i][:, close] for i in indices])
    scores[close] = column_pnl_ratios(sample, days, metric)


def cscv(M, S=DEFAULT_BLOCKS, *, calendar_days, metric="sharpe"):
    """Score price-unit P&L on every half-split using one eligible universe.

    Each row has a calendar exposure weight. NaN denotes an inactive strategy,
    while a recorded zero counts toward its observation total.
    """
    M = np.asarray(M, dtype=float)
    blocks = split_blocks(M, S)
    weights = np.asarray(calendar_days, dtype=float)
    if weights.shape != (len(M),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Expected one finite, positive calendar weight per row.")
    splits = generate_combinations(S)
    block_moments = [pnl_moments(block, metric) for block in blocks]
    counts, means, squared = map(np.stack, zip(*block_moments))
    # The half with the fewest observations must still have a defined ratio.
    enough = np.sort(counts, axis=0)[:S // 2].sum(axis=0) > 2
    if metric == "sortino":
        # Every half contains a loss iff fewer than half the blocks are loss-free.
        risk_defined = (squared > 0).sum(axis=0) > S // 2
        risk_check = "has_downside_every_split"
    else:
        minima = np.array([np.min(np.where(np.isnan(block), np.inf, block), axis=0) for block in blocks])
        maxima = np.array([np.max(np.where(np.isnan(block), -np.inf, block), axis=0) for block in blocks])
        risk_defined = np.ones(M.shape[1], dtype=bool)
        for chosen, _ in splits:
            risk_defined &= maxima[list(chosen)].max(axis=0) > minima[list(chosen)].min(axis=0)
        risk_check = "nonconstant_every_split"
    eligible = enough & risk_defined
    original_indices = np.flatnonzero(eligible)
    N = len(original_indices)
    if N < 2:
        raise ValueError(f"Fewer than two strategies have defined P&L {metric.title()} in every split.")
    excluded = M.shape[1] - N
    if excluded:
        tqdm.write(f"CSCV eligibility: excluded {excluded}/{M.shape[1]} strategies; fixed N={N}.")

    blocks = [block[:, eligible] for block in blocks]
    moments = counts[:, eligible], means[:, eligible], squared[:, eligible]
    block_days = np.array([days.sum() for days in np.split(weights, S)])
    results = []
    for split_id, (train, test) in enumerate(tqdm(splits, desc="CSCV", unit="split")):
        is_days = block_days[list(train)].sum()
        oos_days = block_days[list(test)].sum()
        is_performance = _half_scores(moments, train, is_days, metric)
        _rescore_ties(is_performance, is_performance.max(), blocks, train, is_days, metric)
        winner = np.argmax(is_performance)
        oos_performance = _half_scores(moments, test, oos_days, metric)
        _rescore_ties(oos_performance, oos_performance[winner], blocks, test, oos_days, metric)
        for sample, scores in (("IS", is_performance), ("OOS", oos_performance)):
            if scores.shape != (N,) or not np.isfinite(scores).all():
                raise ValueError(f"Split {split_id} {sample}: expected {N} finite {metric.title()} scores.")

        oos_rank, relative_rank = compute_relative_rank(oos_performance, winner)
        oos_pnl = np.concatenate([blocks[i][:, winner] for i in test])
        results.append({
            "split_id": split_id,
            "selected_idx": original_indices[winner],
            "performance_is": is_performance[winner],
            "performance_oos": oos_performance[winner],
            "oos_rank": oos_rank,
            "relative_rank": relative_rank,
            "logit": compute_logit(relative_rank),
            "benchmark_oos": np.mean(oos_performance),
            "oos_total_pnl": np.nansum(oos_pnl),
            "is_calendar_days": is_days,
            "oos_calendar_days": oos_days,
            "n_strategies": N,
            "is_recorded_observations": int(moments[0][list(train), winner].sum()),
            "oos_recorded_observations": int(np.count_nonzero(~np.isnan(oos_pnl))),
        })

    result = pd.DataFrame(results)
    result.attrs["eligibility"] = pd.DataFrame({
        "column_index": np.arange(M.shape[1]),
        "eligible": eligible,
        "enough_observations_every_split": enough,
        risk_check: risk_defined,
    })
    return result


def run_cscv(returns, S=DEFAULT_BLOCKS, *, metric="sharpe"):
    """Run CSCV on a dated P&L matrix and attach the original strategy IDs."""
    results = cscv(returns.to_numpy(), S=S, calendar_days=calendar_day_weights(returns.index), metric=metric)
    eligibility = results.attrs["eligibility"]
    eligibility["strategy_id"] = returns.columns.to_numpy()[eligibility.column_index]
    results["strategy_id"] = returns.columns.to_numpy()[results["selected_idx"].to_numpy()]
    return results
