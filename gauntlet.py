"""
gauntlet — validation tools for trading strategy candidates.

Five functions that catch the most common ways backtests lie:

    kfold_time_series_cv  — catches regime artifacts
    shuffle_test          — catches noise dressed up as signal
    three_way_split       — prevents validation-set contamination
    feature_parity_audit  — catches search-vs-live code drift
    filter_catch_ratio    — catches net-negative filters

See README.md for usage, or the companion guide for the full methodology.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
import pandas as pd


def kfold_time_series_cv(
    df: pd.DataFrame,
    signal_col: str,
    outcome_col: str,
    timestamp_col: str = "timestamp",
    k: int = 5,
    min_fires_per_fold: int = 10,
) -> dict:
    """
    K-fold time-series cross-validation for a binary trading signal.

    Splits the data into K sequential time blocks. For each fold, the held-out
    block is the test set; the K-1 blocks before/after compose the train set
    (note: this is non-causal in the strict sense — for a strictly causal
    walk-forward, see the `walk_forward` variant in the appendix of the guide).

    For most edge-validation purposes, this k-fold is what you want: it tests
    whether the signal's edge is consistent across multiple held-out regimes
    rather than dependent on a single date-split.

    Parameters
    ----------
    df : DataFrame with at least [timestamp_col, signal_col, outcome_col]
    signal_col : column containing 0/1 — did the rule fire?
    outcome_col : column containing 1 (win) or 0 (loss)
    timestamp_col : column to sort by (default "timestamp")
    k : number of folds (default 5)
    min_fires_per_fold : minimum fires required to compute a fold WR
                        (folds with fewer fires return None for that fold)

    Returns
    -------
    dict with keys:
        folds        — list of per-fold dicts (fold, train_n, test_n, fired_n, wr)
        mean_wr      — average WR across folds with valid samples
        std_wr       — standard deviation across folds
        min_wr       — worst-fold WR
        max_wr       — best-fold WR
        spread       — max_wr - min_wr (a measure of regime sensitivity)
        valid_folds  — number of folds with enough fires to evaluate
        pass_4of5_above — bool, True if 4 of 5 folds above 0.55
    """
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df)
    fold_size = n // k
    results = []

    for i in range(k):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size if i < k - 1 else n
        test = df.iloc[test_start:test_end]
        train = pd.concat([df.iloc[:test_start], df.iloc[test_end:]])

        fired = test[test[signal_col] == 1]
        wr = None if len(fired) < min_fires_per_fold else fired[outcome_col].mean()

        results.append({
            "fold": i + 1,
            "train_n": len(train),
            "test_n": len(test),
            "fired_n": len(fired),
            "wr": wr,
        })

    valid_wrs = [r["wr"] for r in results if r["wr"] is not None]
    if not valid_wrs:
        return {
            "folds": results,
            "mean_wr": None,
            "std_wr": None,
            "min_wr": None,
            "max_wr": None,
            "spread": None,
            "valid_folds": 0,
            "pass_4of5_above": False,
            "error": "no fold had enough fires to evaluate",
        }

    return {
        "folds": results,
        "mean_wr": float(np.mean(valid_wrs)),
        "std_wr": float(np.std(valid_wrs)),
        "min_wr": float(np.min(valid_wrs)),
        "max_wr": float(np.max(valid_wrs)),
        "spread": float(np.max(valid_wrs) - np.min(valid_wrs)),
        "valid_folds": len(valid_wrs),
        "pass_4of5_above": sum(1 for w in valid_wrs if w > 0.55) >= 4,
    }


def shuffle_test(
    df: pd.DataFrame,
    signal_col: str,
    outcome_col: str,
    n_permutations: int = 200,
    seed: int = 42,
) -> dict:
    """
    Permutation test: does the signal carry information beyond chance?

    Permutes outcomes N times. For each permutation, recomputes the win rate
    on the rows where the signal fires. Compares the real WR to the
    distribution of shuffled WRs.

    A signal "passes" if its real WR exceeds the 95th percentile of shuffled
    WRs (equivalent to p < 0.05).

    Critical use: features with statistically significant correlations to
    outcomes can still carry zero monetizable edge. The shuffle test
    distinguishes "correlation" from "actionable signal."

    Parameters
    ----------
    df : DataFrame with [signal_col, outcome_col]
    signal_col : 0/1 column — did the rule fire?
    outcome_col : 1 (win) or 0 (loss)
    n_permutations : default 200 (use 1000+ for tighter p-values)
    seed : RNG seed for reproducibility

    Returns
    -------
    dict with real_wr, shuffled mean/95th/99th percentiles, p_value, pass
    """
    rng = np.random.default_rng(seed)
    fired_mask = (df[signal_col] == 1).values
    fired_count = fired_mask.sum()

    if fired_count == 0:
        return {"error": "signal never fires", "pass": False}

    real_wr = float(df.loc[fired_mask, outcome_col].mean())

    outcomes = df[outcome_col].values.copy().astype(float)
    shuffled_wrs = np.empty(n_permutations)
    for i in range(n_permutations):
        rng.shuffle(outcomes)
        shuffled_wrs[i] = outcomes[fired_mask].mean()

    p_value = float((shuffled_wrs >= real_wr).mean())

    return {
        "real_wr": real_wr,
        "fired_count": int(fired_count),
        "shuffled_mean": float(shuffled_wrs.mean()),
        "shuffled_std": float(shuffled_wrs.std()),
        "shuffled_95th": float(np.percentile(shuffled_wrs, 95)),
        "shuffled_99th": float(np.percentile(shuffled_wrs, 99)),
        "p_value": p_value,
        "pass": p_value < 0.05,
    }


def three_way_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    timestamp_col: str = "timestamp",
) -> dict:
    """
    Sequential time-preserving 3-way split into TRAIN / VAL / TEST.

    TRAIN: build candidate rules.
    VAL:   select hyperparameters / pick winner from search.
    TEST:  single-shot final validation. Do not look at until reporting.

    Without a third split, hyperparameter selection contaminates your TEST set
    and you have no honest out-of-sample estimate of forward performance.

    Parameters
    ----------
    df : DataFrame to split
    train_frac : fraction for TRAIN (default 0.6)
    val_frac : fraction for VAL (default 0.2)
                 (TEST is the remainder)
    timestamp_col : column to sort by

    Returns
    -------
    dict with 'train', 'val', 'test' DataFrames
    """
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1.0 (leave room for TEST)")

    df = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    return {
        "train": df.iloc[:train_end].copy(),
        "val": df.iloc[train_end:val_end].copy(),
        "test": df.iloc[val_end:].copy(),
        "split_indices": (train_end, val_end),
        "split_sizes": (train_end, val_end - train_end, n - val_end),
    }


def feature_parity_audit(
    backtest_features: pd.DataFrame,
    live_features: pd.DataFrame,
    timestamp_col: str = "timestamp",
    n_samples: int = 10,
    tolerance: float = 1e-9,
    seed: int = 0,
) -> dict:
    """
    Sample N timestamps. Confirm every feature value matches between
    backtest-computed and live-computed features to within tolerance.

    Catches the embarrassing class of bug where your backtest validated
    one strategy and your live system trades another (slightly different)
    one. Common causes: different rolling-window lengths, different source
    data series, bar-open vs bar-close triggers.

    Parameters
    ----------
    backtest_features : DataFrame with timestamp + feature columns
    live_features : DataFrame with same schema, computed by live system
    timestamp_col : the join key
    n_samples : how many random timestamps to spot-check (default 10)
    tolerance : max allowed numerical difference per feature (default 1e-9)
    seed : RNG seed for reproducibility

    Returns
    -------
    dict with samples_checked, issues_found, issues (list of strings), pass
    """
    rng = random.Random(seed)
    available_ts = list(backtest_features[timestamp_col])
    if len(available_ts) < n_samples:
        n_samples = len(available_ts)
    sample_ts = rng.sample(available_ts, n_samples)

    issues = []
    feature_cols = [c for c in backtest_features.columns if c != timestamp_col]

    for ts in sample_ts:
        bt_rows = backtest_features[backtest_features[timestamp_col] == ts]
        live_rows = live_features[live_features[timestamp_col] == ts]

        if len(bt_rows) == 0:
            issues.append(f"{ts}: no backtest record")
            continue
        if len(live_rows) == 0:
            issues.append(f"{ts}: no live record")
            continue

        bt = bt_rows.iloc[0]
        live = live_rows.iloc[0]

        for col in feature_cols:
            if col not in live.index:
                issues.append(f"{ts}: column '{col}' missing from live")
                continue
            bt_val, live_val = bt[col], live[col]
            try:
                diff = abs(float(bt_val) - float(live_val))
                if diff > tolerance:
                    issues.append(
                        f"{ts}: {col} backtest={bt_val} live={live_val} (diff={diff:.2e})"
                    )
            except (TypeError, ValueError):
                if bt_val != live_val:
                    issues.append(f"{ts}: {col} backtest={bt_val!r} live={live_val!r}")

    return {
        "samples_checked": n_samples,
        "feature_columns": feature_cols,
        "issues_found": len(issues),
        "issues": issues,
        "pass": len(issues) == 0,
    }


def filter_catch_ratio(
    df: pd.DataFrame,
    filter_col: str,
    outcome_col: str,
) -> dict:
    """
    Two-sided evaluation of a binary filter.

    A filter is net-positive only when it catches more losers than the
    winners it sacrifices, i.e. catch_ratio > baseline_loss_to_win_ratio.
    A filter that "lifts win rate by 5pp" might still be net-negative if
    it rejects three winners for every loser caught.

    Parameters
    ----------
    df : DataFrame with [filter_col, outcome_col]
    filter_col : 1 = trade kept, 0 = trade rejected by filter
    outcome_col : 1 = win, 0 = loss

    Returns
    -------
    dict reporting kept/rejected stats and the net verdict
    """
    kept = df[df[filter_col] == 1]
    rejected = df[df[filter_col] == 0]

    kept_wr = float(kept[outcome_col].mean()) if len(kept) > 0 else None
    rejected_wr = float(rejected[outcome_col].mean()) if len(rejected) > 0 else None
    baseline_wr = float(df[outcome_col].mean())

    winners_sacrificed = int(rejected[outcome_col].sum())
    losers_caught = int((rejected[outcome_col] == 0).sum())
    catch_ratio = losers_caught / max(winners_sacrificed, 1)

    baseline_losers = int((df[outcome_col] == 0).sum())
    baseline_winners = int(df[outcome_col].sum())
    baseline_ratio = baseline_losers / max(baseline_winners, 1)

    return {
        "baseline_wr": baseline_wr,
        "kept_n": int(len(kept)),
        "rejected_n": int(len(rejected)),
        "kept_wr": kept_wr,
        "rejected_wr": rejected_wr,
        "wr_lift": (kept_wr - baseline_wr) if kept_wr is not None else None,
        "winners_sacrificed": winners_sacrificed,
        "losers_caught": losers_caught,
        "catch_ratio": catch_ratio,
        "baseline_ratio": baseline_ratio,
        "net_positive": catch_ratio > baseline_ratio,
    }


__all__ = [
    "kfold_time_series_cv",
    "shuffle_test",
    "three_way_split",
    "feature_parity_audit",
    "filter_catch_ratio",
]
