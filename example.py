"""
End-to-end example: run all five gauntlet tools on a synthetic dataset.

This generates a fake backtest output (signal + outcomes) where the signal
DOES carry real edge (a 65% true win rate vs 50% baseline). The Gauntlet
should validate it as real.

Run: python example.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gauntlet import (
    kfold_time_series_cv,
    shuffle_test,
    three_way_split,
    feature_parity_audit,
    filter_catch_ratio,
)


def make_synthetic_backtest(n: int = 2000, true_edge_wr: float = 0.65, seed: int = 42) -> pd.DataFrame:
    """
    Build a synthetic backtest dataframe:
      - n rows, each one a 'bar'
      - signal fires on ~25% of bars
      - on fired bars, outcome has true_edge_wr probability of being a win
      - on non-fired bars, outcome is 50/50 (no edge)

    Real strategies aren't this clean. The synthetic case lets you see what
    the tools report when there IS edge, so you can recognize the shape of
    a passing result.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2022-01-01", periods=n, freq="h")
    signal = (rng.random(n) < 0.25).astype(int)
    outcome = np.where(
        signal == 1,
        (rng.random(n) < true_edge_wr).astype(int),
        (rng.random(n) < 0.50).astype(int),
    )
    return pd.DataFrame({
        "timestamp": timestamps,
        "signal": signal,
        "outcome": outcome,
    })


def divider(title: str) -> None:
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}")


def main() -> None:
    df = make_synthetic_backtest()
    print(f"Synthetic backtest: {len(df)} rows, "
          f"{df['signal'].sum()} fires, "
          f"raw fired-set WR = {df.loc[df['signal'] == 1, 'outcome'].mean():.3f}")

    # ---- Step 1: three-way split ----
    divider("Step 1: three_way_split")
    splits = three_way_split(df, train_frac=0.6, val_frac=0.2)
    print(f"  TRAIN: {len(splits['train'])} rows")
    print(f"  VAL:   {len(splits['val'])} rows")
    print(f"  TEST:  {len(splits['test'])} rows  (sealed until final report)")

    # ---- Step 2: k-fold time-series CV ----
    divider("Step 2: kfold_time_series_cv")
    cv = kfold_time_series_cv(df, signal_col="signal", outcome_col="outcome", k=5)
    fold_wrs = [f"{fold['wr']:.3f}" if fold['wr'] is not None else "n/a" for fold in cv['folds']]
    print(f"  Per-fold WRs: {fold_wrs}")
    print(f"  Mean WR:      {cv['mean_wr']:.3f}")
    print(f"  Std WR:       {cv['std_wr']:.3f}")
    print(f"  Spread:       {cv['spread']:.3f} (max - min)")
    print(f"  Pass (4/5 above 0.55): {cv['pass_4of5_above']}")

    # ---- Step 3: shuffle test ----
    divider("Step 3: shuffle_test")
    shuf = shuffle_test(df, signal_col="signal", outcome_col="outcome", n_permutations=200)
    print(f"  Real WR:           {shuf['real_wr']:.3f}")
    print(f"  Shuffled mean:     {shuf['shuffled_mean']:.3f}")
    print(f"  Shuffled 95th:     {shuf['shuffled_95th']:.3f}")
    print(f"  Shuffled 99th:     {shuf['shuffled_99th']:.3f}")
    print(f"  p-value:           {shuf['p_value']:.4f}")
    print(f"  Pass (p < 0.05):   {shuf['pass']}")

    # ---- Step 4: feature parity audit (synthetic — same df vs itself, should pass) ----
    divider("Step 4: feature_parity_audit")
    bt_feat = df[["timestamp", "signal", "outcome"]].copy()
    live_feat = bt_feat.copy()
    audit = feature_parity_audit(bt_feat, live_feat, n_samples=10)
    print(f"  Samples checked: {audit['samples_checked']}")
    print(f"  Issues found:    {audit['issues_found']}")
    print(f"  Pass:            {audit['pass']}")
    # Now demonstrate a failing audit by corrupting one feature in 'live'
    live_corrupted = live_feat.copy()
    live_corrupted.loc[live_corrupted.index[0], "signal"] = 1 - live_corrupted.iloc[0]["signal"]
    audit_fail = feature_parity_audit(bt_feat, live_corrupted, n_samples=len(bt_feat), seed=1)
    print(f"  (Corrupted live demo) issues_found: {audit_fail['issues_found']}, pass: {audit_fail['pass']}")

    # ---- Step 5: filter catch ratio ----
    divider("Step 5: filter_catch_ratio")
    # Pretend the 'signal' column is a filter applied to the entire universe.
    # Outcome is "would this bar have been a winner if traded?"
    catch = filter_catch_ratio(df, filter_col="signal", outcome_col="outcome")
    print(f"  Baseline WR:        {catch['baseline_wr']:.3f}")
    print(f"  Kept WR:            {catch['kept_wr']:.3f}  (n={catch['kept_n']})")
    print(f"  Rejected WR:        {catch['rejected_wr']:.3f}  (n={catch['rejected_n']})")
    print(f"  WR lift:            {catch['wr_lift']:.3f}")
    print(f"  Winners sacrificed: {catch['winners_sacrificed']}")
    print(f"  Losers caught:      {catch['losers_caught']}")
    print(f"  Catch ratio:        {catch['catch_ratio']:.3f}")
    print(f"  Baseline L:W ratio: {catch['baseline_ratio']:.3f}")
    print(f"  Net positive:       {catch['net_positive']}")

    divider("Summary")
    passes = [
        ("k-fold CV", cv["pass_4of5_above"]),
        ("shuffle test", shuf["pass"]),
        ("parity audit (clean)", audit["pass"]),
        ("catch ratio net-positive", catch["net_positive"]),
    ]
    for name, p in passes:
        marker = "PASS" if p else "FAIL"
        print(f"  [{marker}]  {name}")

    print("\nThis synthetic signal passed because it was constructed with real edge.")
    print("Your real strategies will fail many of these. That's the point.\n")


if __name__ == "__main__":
    main()
