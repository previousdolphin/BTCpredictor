# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MATLAB implementation of the Bayesian regression Bitcoin price prediction algorithm from Shah & Zhang's 2014 MIT paper (https://arxiv.org/pdf/1410.1231v1.pdf). The code learns price patterns from historical BTC data, fits feature weights via Differential Evolution, then simulates a buy/sell trading strategy and reports profit, win rate, and prediction error.

Written for MATLAB R2016b. Requires the Statistics and Machine Learning Toolbox (`kmeans`, `zscore`) and, by default, the Parallel Computing Toolbox (`parpool`).

## Running the code

There is no build system, linter, or test framework. Everything runs inside MATLAB from the repo root:

- **Full pipeline:** run `algotrading.m`. Expects `okcoin5s.csv` in the working directory (columns: timestamp, price, ask volume, bid volume, at 5-second intervals). The price CSVs are NOT in this repo — they live at https://bitbucket.org/anvitapandit/btcpredictor (too large for GitHub).
- **Evaluate on new data:** run `test.m` after a full pipeline run has produced `thetas.mat`. It expects a `results.csv` in the same format.
- If `parpool` fails on your machine, comment out the pool lines in `algotrading.m` and set `UseParallel` to 0 (noted in a comment there).
- Plotting (`make_plots.m`) cannot run under MATLAB's `-nojvm` flag.

## Architecture

The pipeline in `algotrading.m` splits the price series into three equal-purpose segments (breakpoint `b = 20000`, data downsampled from 5s to 10s ticks) and runs three steps:

1. **Pattern learning (prices1):** builds all consecutive intervals of length 180/360/720 ticks, each labeled with the next-tick price change; k-means clusters each length into 100 centers; z-scores the centers (but not the price-jump label in the last column); then `ys_sampEntropy.m` picks the 20 highest-entropy patterns per length (`kmeans180s`, `kmeans360s`, `kmeans720s`).
2. **Weight fitting (prices2):** at each time step, `bayesian.m` computes the expected price change `dp_i` for each interval length by exp-weighted similarity against the 20 patterns. These become regression features; the actual next-tick price change is the target. Feature/target matrices are saved to `reg.mat`, then `Rundeopt.m` runs the Differential Evolution optimizer, whose cost function `objfun.m` loads `reg.mat` and minimizes the linear-model residual. The resulting weights land in `FVr_x` in the workspace.
3. **Trading simulation (prices3):** `brtrade.m` loads `thetas.mat`, predicts `dp = theta0 + theta·[dp1 dp2 dp3]` at each step, and buys/sells one BTC around fixed thresholds (long-only; no shorting). `make_plots.m` prints stats and plots buy/sell points.

### State passed between stages via .mat files

Scripts communicate through files, not function arguments:

- `reg.mat` (`regressorX`, `regressorY`) — bridge from step 2 to `objfun.m`. Deleted at the top of `algotrading.m` on each run.
- `thetas.mat` (`theta`, `theta0`, plus the three `kmeans*` pattern matrices) — everything `brtrade.m`/`test.m` need to trade. This is the trained model.

`Rundeopt.m` and `algotrading.m` are scripts (not functions), so they share the base workspace — `Rundeopt` reads nothing explicitly but leaves `FVr_x` behind for `algotrading.m` to pick up.

### Third-party code

- `deopt.m`, `Rundeopt.m`, `objfun.m`, `left_win.m`, `step.m` — Rainer Storn's Differential Evolution optimizer (http://www1.icsi.berkeley.edu/~storn/code.html), adapted. Follows its own `FVr_`/`S_`/`I_` Hungarian naming convention; keep that style when touching these files.
- `ys_sampEntropy.m` — sample entropy implementation by YangSong (comments are in GBK-encoded Chinese; avoid re-encoding the file).

### Known quirks (intentional / documented in comments)

- The `r` order-flow feature `(bidVolume - askVolume)/(bidVolume + askVolume)` from the paper is currently **disabled** — commented out in `algotrading.m` and `brtrade.m` (`theta(4)*r` unused), though `Rundeopt.m` still optimizes 5 parameters (`I_D = 5`); the extra weight is simply never read.
- In `algotrading.m`, sample entropy is computed over indices `1:180` for all three pattern lengths. The TODO comment notes this is technically wrong indexing but yields better profits than the "correct" version — don't "fix" it silently.
- In `brtrade.m`, `fee = 0` is hardcoded just before use, overriding the function's `fee` argument, so the fixed thresholds `tfee_buy = 0.001` / `tfee_sell = 0.003` are always used. Any open position is force-closed at the end of the simulation.
- `vecsim.m` (correlation-style similarity) and `myfunc.m` (a GARCH-with-jumps likelihood) are currently unused by the pipeline; `bayesian.m` uses a squared-L2-norm exponential kernel instead of `vecsim`.
