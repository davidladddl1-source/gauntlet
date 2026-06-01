# gauntlet

**A small Python toolkit for killing bad trading strategies before live money does.**

Most trading backtests look great. Most of them are lying to you. This repo gives you the five tools that catch the most common lies:

1. **K-fold time-series cross-validation** — catches regime artifacts that single date-splits hide
2. **Random shuffle test** — catches "edges" that are actually noise
3. **Three-way TRAIN/VAL/TEST splitter** — prevents validation-set contamination
4. **Feature-parity audit** — catches the search-vs-live code drift that turns 70% backtests into 50% live results
5. **Two-sided filter catch-ratio reporter** — catches filters that look like they help but sacrifice more winners than losers caught

These are extracted from a 9-step protocol called **The Gauntlet**. The full methodology — 9 steps, 15 anti-patterns, a worked example, and the case studies behind each lesson — is in the [companion guide](#the-full-guide).

---

## Why this exists

I spent a lot of time building trading strategies that looked great in backtest and bled out in live trading. Each failure had the same shape: a validation methodology that wasn't strict enough.

I wrote down every failure mode and the test that would have caught it. The code in this repo is what I now run on every strategy candidate. If it fails any of these, I don't deploy it.

The code is free. The full writeup explaining when and why to use each function — and the 15 anti-patterns these don't directly catch but you still need to know — is the [paid guide](#the-full-guide).

---

## Install

```bash
git clone https://github.com/davidladddl1-source/gauntlet.git
cd gauntlet
pip install -r requirements.txt
```

Or just copy `gauntlet.py` into your project. Single file. No package, no dependencies beyond `numpy` and `pandas`.

**Tested on:** Python 3.12, numpy 2.4, pandas 3.0. Should work cleanly on Python 3.9+ with numpy 1.20+ / pandas 1.3+.

**Always use a venv.** If you're planning to drop these into a production cron job: run `python -m py_compile gauntlet.py example.py` before deploying, and invoke long-running scripts with `python -u` so output isn't lost in a crash.

---

## Quick start

```python
import pandas as pd
from gauntlet import (
    kfold_time_series_cv,
    shuffle_test,
    three_way_split,
    feature_parity_audit,
    filter_catch_ratio,
)

# Your backtest output: a DataFrame with timestamp, signal (0/1), outcome (1=win, 0=loss)
df = pd.read_csv("my_backtest.csv")

# Step 1: validate with k-fold time-series CV
result = kfold_time_series_cv(df, signal_col="signal", outcome_col="outcome", k=5)
print(f"K-fold mean WR: {result['mean_wr']:.3f}")
print(f"Pass (4/5 folds above 55%): {result['pass_4of5_above']}")

# Step 2: confirm the signal carries real information
shuf = shuffle_test(df, signal_col="signal", outcome_col="outcome", n_permutations=200)
print(f"Real WR: {shuf['real_wr']:.3f}")
print(f"95th percentile of shuffled: {shuf['shuffled_95th']:.3f}")
print(f"Pass (p < 0.05): {shuf['pass']}")
```

Run `python example.py` to see all five tools applied to a synthetic dataset end-to-end.

---

## The five tools

### `kfold_time_series_cv(df, signal_col, outcome_col, k=5)`

Splits your data into K sequential time blocks, trains on the K-1 blocks before each, tests on the held-out block. Returns per-fold win rate, mean, std, and a pass/fail verdict.

**Use when:** You have a strategy candidate that looked good on a single TRAIN/TEST split.

**Catches:** Regime artifacts. Drift. The 82.6% → 67.4% collapse pattern.

### `shuffle_test(df, signal_col, outcome_col, n_permutations=200)`

Permutes outcomes N times. Checks whether your real win rate exceeds the 95th percentile of the shuffled distribution. Returns p-value and pass/fail.

**Use when:** You found a feature that correlates with outcomes and want to know if the correlation is monetizable.

**Catches:** Real correlations that carry no actionable edge. Noise dressed up as signal.

### `three_way_split(df, train_frac=0.6, val_frac=0.2)`

Sequential 60/20/20 split preserving time order. TRAIN for building, VAL for hyperparameter selection, TEST for single-shot final validation.

**Use when:** Always, before you start a strategy build. If you only have TRAIN/TEST, your hyperparameter selection contaminates your TEST set.

**Catches:** The subtle look-ahead bias of "I tuned on the validation set, then reported validation numbers."

### `feature_parity_audit(backtest_features, live_features, n_samples=10)`

Samples N timestamps. Confirms every feature value matches between backtest and live computation, to machine precision.

**Use when:** Before any strategy goes live. After any change to the feature computation pipeline.

**Catches:** The most embarrassing class of bug — your live system computing a different feature than your backtest validated. Example: search code using one yield series, live code using a closely related but different one. Different signal entirely.

### `filter_catch_ratio(df, filter_col, outcome_col)`

Reports kept_WR, rejected_WR, winners_sacrificed, losers_caught, and the catch ratio. A filter is net-positive only when `catch_ratio > 1`.

**Use when:** You added a filter and want to know if it's actually helping.

**Catches:** Filters that lift kept-set win rate by 5pp while sacrificing three winners for every loser caught. Net-negative deployments that look net-positive on the headline number.

---

## What this repo doesn't do

- It doesn't give you a strategy.
- It doesn't run your backtest. (Bring your own backtest output.)
- It doesn't replace domain judgment. A strategy can pass all five tests and still be a bad idea for reasons these tools can't see.
- It doesn't catch every failure mode. There are 15 anti-patterns I've documented; these five tools catch the most mechanical ones. The full list, and the ones you need to spot by reading rather than running code, are in [the guide](#the-full-guide).

---

## The full guide

The 30-page companion guide, **Your Backtest Is Lying: The Brutal Guide to Killing Your Own Bad Trading Ideas Before the Market Does**, contains:

- The full 9-step Gauntlet protocol (this repo implements 4 of the 9)
- All 15 anti-patterns with real case studies
- The mechanism-first 5-point design checklist
- A complete worked example walking a real composite strategy through every step

$29 on Gumroad: https://davidladd.gumroad.com/l/gauntlet?utm_source=github&utm_medium=readme

Or skip it. The code here is enough to catch the most common lies. The guide is for when you want the full methodology and the war stories.

---

## License

MIT. Use it, fork it, ship it, integrate it into whatever you're building. No attribution required but appreciated.

---

## Contributing

Issues and PRs welcome, especially:

- Bug reports with reproducible failing test cases
- Additional anti-patterns I haven't seen yet (with case studies)
- Port to R / Julia / other languages

Not welcome:

- "Add my indicator" PRs
- "Add my strategy" PRs
- Anything that turns this into a strategy library instead of a validation library

---

## About

Built by David after years of watching trading strategies that looked great in backtest die in live trading the same handful of ways. The full methodology — including the 5 anti-patterns this repo doesn't catch in code, only in reading — is in [the guide](#the-full-guide).
