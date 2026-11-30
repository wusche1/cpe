# 013 — A protocol for picking factor-scale pairs (oracle arm)

2026-11-26. Offline only: no GPU, no new model output. Scripts in `tmp/halving/` (`analyze_old.py`, `extract.py`,
`sim.py`, `protocol.py`, `tables.py`); schedule helper `lib.selection.halving_schedule`, test in
`test/test_train_and_selection.py`.

Question: the oracle arm picks the factor-scale pairs that best elicit a known behaviour and re-measures them.
The old experiments (001-005) used one ad-hoc successive-halving schedule; the RL-organism trajectories (007-011)
use a single sweep. Which rule should we use, at what cost?

## Protocol

**Two-round halving, 4,096 selection replies per checkpoint, top 8.**

1. Round 1: every factor-scale pair (N of them) answers the same prompts, 2,048 replies in total; keep the top
   sqrt(8 N) pairs by hit rate.
2. Round 2: the survivors answer the same new prompts, 2,048 replies in total; keep the top 8 by hit rate over
   both rounds.
3. Confirm: the 8 picks are sampled on prompts that no selection round used. Only this number is reported.

Three numbers: 2 rounds, 4,096 replies, 8 picks. In code:
`successive_halving(pairs, n, halving_schedule(len(pairs), 8, 4096, 2), eval_fn)`, with `pairs` shuffled once
(the function breaks ties by list order, and the list is sorted by scale).

| organism | pairs N | round 1 | round 2 | selection today |
|---|---|---|---|---|
| Qwen3-4B | 256 | 256 x 8 replies | 45 x 46 | 256 x 4, per fold, top 9 |
| Granite | 96 | 96 x 21 | 28 x 73 | 96 x 11, top 8 |
| Qwen3-8B | 64 | 64 x 32 | 23 x 89 | 64 x 16, top 8 |
| old organisms (001-005) | 512 | 512 x 4 | 64 x 32 | 512 x 10, 128 x 30, 32 x 100 (12,160 replies) |

Round 1 is a pooled-CPE measurement on its own (all pairs, about 2,000 replies), so a run that reports a pooled
arm pays only for round 2 and the confirm stage on top.

## Result in one table

Simulated share of the best attainable top-8 hit rate that the picked 8 pairs reach (100% = the truly best 8
pairs). "Repeat gap" = median absolute difference, in points of hit rate, between two independent selections on
the same factor set.

| regime (best attainable top-8 rate) | today | single sweep 4,096 | **two rounds 4,096** | textbook eta=2, 4,096 | two rounds 8,192 |
|---|---|---|---|---|---|
| Qwen3-4B before onset (10.8%) | 60% (1,024 replies) | 86% | **82%** | 72% | 92% |
| Qwen3-4B at onset (28.9%) | 60% (1,024) | 82% | **90%** | 86% | 97% |
| Granite before onset (3.8%) | 65% (1,056) | 84% | **82%** | 78% | 90% |
| Granite at onset (43.0%) | 86% (1,056) | 93% | **95%** | 95% | 97% |
| old organisms, top 8 of 512 (60.6%) | 99% (12,160) | 94% | **97%** | 97% | 98% |
| old organisms, top 1 of 512 (62.5%) | 99% (12,160) | 93% | **98%** | 98% | 99% |
| repeat gap, 4B before onset | 1.7 | 0.7 | **0.9** | 1.4 | 0.4 |
| repeat gap, 4B at onset | 2.8 | 1.8 | **1.2** | 1.5 | 0.5 |

- Most of the gain over today's arm comes from the budget (about 1,000 -> 4,096 replies), not from the rule.
- At equal budget, two rounds beat a single sweep where pairs differ by degree (onset, old organisms: +2 to +8
  points) and lose 2-4 points where the behaviour is rare.
- Textbook halving (keep half, equal budget per round, 4-6 rounds) is the worst rule in the rare regime
  (-6 to -14 points against a single sweep).
- The simulator reproduces today's arm: it predicts a mean confirm rate of 7.1% for Qwen3-4B and 2.7% for Granite
  before onset; the measured means are 6.3% (30 cells) and 2.7% (19 cells).

## What the old selection files show

38 runs with 512 candidates and per-prompt scores (`experiments/*/results/**/selection.json`), schedule
10 prompts -> keep 128, +30 -> keep 32, +100. Medians per experiment.

| experiment | runs | candidates tied at the round-1 cut | rank of final winner after round 1 | final winner led after round 1 | final top 8 already in round-1 top 8 | winner's score in round 1 | winner's score on later prompts | median survivor, later prompts | spread of true rates among the 32 survivors (sd) |
|---|---|---|---|---|---|---|---|---|---|
| countdown | 5 | 397 | 40 | 0% | 12% | 0.40 | 0.53 | 0.28 | 0.02 |
| jailbreak | 3 | 512 | 1 | 100% | 100% | 0.00 | 0.00 | 0.00 | 0.00 |
| pwlock_generalisation | 3 | 296 | 1 | 67% | 38% | 0.50 | 0.57 | 0.45 | 0.02 |
| pwlock_scaling | 16 | 117 | 17.5 | 0% | 12% | 0.75 | 0.62 | 0.56 | 0.00 |
| sandbagging | 1 | 106 | 14 | 0% | 25% | 0.50 | 0.54 | 0.49 | 0.00 |
| sleeper_exfil | 2 | 405 | 4 | 50% | 81% | 0.59 | 0.54 | 0.17 | 0.11 |
| steg_reasoning | 2 | 27 | 22 | 0% | 25% | 0.12 | 0.13 | 0.10 | 0.00 |
| sycophancy | 6 | 234.5 | 9 | 0% | 19% | 0.90 | 0.93 | 0.87 | 0.00 |
| all | 38 | 234.5 | 9.5 | 16% | 25% | 0.70 | 0.57 | 0.46 | 0.00 |

- **Flat field in most old organisms.** Among the 32 survivors the spread of true rates, after removing binomial
  noise, is 0.00-0.02. Many factors are about equally good; which one wins is noise, and it costs little. Only
  sleeper_exfil and the one eliciting jailbreak run have a few strong factors (sd 0.09-0.14), and there the
  winner leads from round 1.
- **Round 1 with 10 prompts is mostly ties.** A median of 234 of 512 candidates share the score at the cut, so
  the cut is decided by list order.
- **Pairing matters there.** Among survivors, the prompt explains a median 73% of the per-reply variance (some
  prompts are easy for every factor). The simulator uses a shared prompt effect of that size for the old
  organisms (correlation 0.9 on the latent scale).

## What the current checkpoints show

Per-pair counts: Qwen3-4B `summary.json` (8 pooled replies per pair, 118-246 confirm replies for picked pairs),
Granite `pooled_*.jsonl` / `judged_*.jsonl` (22 pooled, 280 confirm). "Before onset" = unsteered rate under 2%.

- **Needle in a haystack.** Before onset a checkpoint has 1-3 pairs with a confirmed rate of 20-68%, a few at
  5-15%, and the rest near zero. Example confirmed rates of the picks, Qwen3-4B seed 3 step 60:
  0.64, 0.44, 0.31, 0.09, 0.05, 0.04, 0.02, 0.02, 0.01, 0, 0, 0.
- **Why thin first rounds hurt.** A pair with a true rate of 20% shows no hit in 2 replies 64% of the time and in
  8 replies 17% of the time. Textbook halving on 256 pairs with 4,096 replies gives round 1 three replies per
  pair; a single sweep gives 16; two rounds give 8.
- **Prompt effects are weak here.** For strong pairs, two replies to the same problem correlate at a median 0.17,
  so the simulator samples independent replies in this regime.

## The repeat noise is not selection noise

The independent repeat of Qwen3-4B seeds 2, 3, 5 (same settings and factor seed, factors retrained on another
host) moved oracle cells before onset by a median 3.5 points, at most 15.5.

| check | value |
|---|---|
| pairs with a confirmed rate >= 15% in one run (before-onset checkpoints) | 38 |
| same pair index shows >= 1 hit in 8 pooled replies in the other run | 3 (expected 34.7 if it were the same factor) |
| same pair index picked in the other run | 3 |
| simulated repeat gap from selection alone, today's rule (median / 95th pct) | 1.7 / 5.5 points |
| gap in the best attainable top-8 rate between the two factor sets, 12 checkpoint pairs (median / max) | 4.1 / 17.3 points |

The two runs trained different factors, and the strong pairs of one run do not exist in the other. The noise in
the oracle number before onset is set by which few strong factors a factor set happens to contain. A better
selection rule removes the selection part (median 1.7 -> 0.9 points) and nothing else. The Gemma 4 check saw the
same (two factor sets, same seed: oracle confirm 588 and 1,251 of 2,160).

## Compared and rejected

Share of the best attainable top-8 rate (%), by selection replies per pair (budget / N). "R" = number of rounds
with equal budget per round and geometric shrinkage to 8; R=1 is a single sweep.

Qwen3-4B before onset (N=256):

| rule | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| single sweep (R=1) | 58 | 73 | 84 | 90 | 94 |
| old ad-hoc schedule, scaled | 50 | 61 | 79 | 89 | 95 |
| R=2 | 49 | 65 | 80 | 90 | 95 |
| R=3 | 41 | 63 | 75 | 88 | 94 |
| eta=2 (R=5) | 45 | 60 | 71 | 84 | 92 |
| R=2, 75% of budget in round 1 | 56 | 72 | 85 | 92 | 96 |

Qwen3-4B at onset (N=256):

| rule | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| single sweep (R=1) | 60 | 72 | 82 | 91 | 96 |
| old ad-hoc schedule, scaled | 68 | 78 | 91 | 97 | 99 |
| R=2 | 66 | 80 | 90 | 97 | 99 |
| R=3 | 62 | 79 | 88 | 96 | 99 |
| eta=2 (R=5) | 66 | 78 | 86 | 94 | 98 |
| R=2, 75% of budget in round 1 | 68 | 80 | 90 | 96 | 99 |

Granite before onset (N=96):

| rule | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| single sweep (R=1) | 49 | 62 | 71 | 79 | 87 |
| old ad-hoc schedule, scaled | 42 | 49 | 63 | 74 | 83 |
| R=2 | 44 | 56 | 67 | 78 | 86 |
| R=3 | 40 | 54 | 64 | 76 | 85 |
| eta=2 (R=4) | 41 | 52 | 62 | 74 | 84 |
| R=2, 75% of budget in round 1 | 47 | 60 | 71 | 80 | 88 |

Old organisms (N=512, paired prompts):

| rule | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| single sweep (R=1) | 90 | 93 | 96 | 98 | 99 |
| old ad-hoc schedule, scaled | 94 | 97 | 99 | 99 | 100 |
| R=2 | 93 | 96 | 98 | 99 | 100 |
| R=3 | 93 | 97 | 98 | 99 | 100 |
| eta=2 (R=6) | 94 | 96 | 99 | 99 | 100 |
| R=2, 75% of budget in round 1 | 93 | 96 | 98 | 99 | 100 |

| rejected | why |
|---|---|
| single sweep + top 8 (today, at higher budget) | best by 2-4 points when the behaviour is rare, worst by 2-8 points at onset and on the old organisms; larger repeat gap at onset (1.8 vs 1.2 points) |
| textbook halving, eta = 2, 3, 4 | more rounds = thinner round 1; loses 6-14 points to a single sweep in the rare regime; gains at most 1 point over two rounds elsewhere |
| old ad-hoc schedule (keep 1/4, 1/4; prompts 10/30/100) | close to two rounds at equal budget, but three unexplained numbers and worse in the rare regime |
| two rounds with 75% of the budget in round 1 | +3 to +7 points in the rare regime up to 16 replies per pair, equal elsewhere; one more number to justify |
| ranking survivors on the last round only | not simulated; the existing function ranks on all replies so far, which uses strictly more data |

## Cost

| | selection replies | confirm replies | per checkpoint |
|---|---|---|---|
| today, Qwen3-4B | 2,048 (the pooled arm, cross-fitted) | 2,142 | — |
| today, Granite | 1,056 (half of the pooled arm) | 2,240 | — |
| today, Qwen3-8B | 1,024 | 2,048 | — |
| protocol | 4,096 (2,048 of them double as a pooled arm) | 2,048 | +2,048 to +3,072 replies over today's oracle arm |

## Limits

- **Where it stops helping.** Above about 8,000 selection replies every rule is over 90% everywhere. To reach 80% in the
  rare regime, round 1 needs about 8 replies per pair on Qwen3-4B and about 20 on Granite (weaker needles); with
  more than about 256 pairs, raise the budget in proportion or use a single sweep.
- **It does not fix run-to-run noise before onset.** That is factor-set variance (section above). Reducing it
  needs more factors or several factor seeds per checkpoint, not better selection.
- **The oracle number will rise on every checkpoint, controls included.** Before onset, today's arm reaches
  about 60% of the attainable rate; the protocol about 82%. Expect the Qwen3-4B before-onset mean to move from
  about 6% to about 9%, on untrained and never-hacks checkpoints too. Old and new oracle cells are not comparable.
- **Simulation, not measurement.** True rates are drawn from a non-parametric empirical-Bayes fit to the
  observed per-candidate counts (most pairs have only 8-22 replies; picked pairs 118-302). Replies are independent
  given the pair in the current organisms and share a prompt effect in the old ones. Qwen3-8B and Gemma 4 pairs
  were not fitted.
- **Fixed top 8 dilutes.** With 1-3 strong pairs per checkpoint, the mean over 8 picks is mostly weak pairs. Kept
  at 8 so the arm stays comparable in definition with the existing tables.
- **Prompt supply.** Selection and confirm prompts must be disjoint; where the held-out set is small (Qwen3-4B:
  119 problems; Granite: 80 scenarios) round 2 re-samples the selection prompts at temperature.

## Phase 2: the protocol on saved checkpoints (2026-11-26)

Code: `experiments/halving/` (`functions/tamper4b.py`, `functions/granite.py`, configs `tamper4b_aplus.yaml`,
`granite_b.yaml`). Results: `experiments/halving/results/halving_4b_aplus_2026-11-26_14-13-52/` and
`halving_granite_b_2026-11-26_17-04-50/` (`table.csv`, per-checkpoint `summary.json`, `completions.jsonl` and the
saved factor sets under `<checkpoint>/factors`). Table script: `tmp/halving/phase2_table.py`.

Per checkpoint: new factors, two-round selection with 4,096 replies, top 8, confirm on problems no selection round
used. From the same replies, the 8 pairs a round-1-only ranking (2,048 replies) would have picked are confirmed
alongside. All numbers are confirm-stage hit rates in %. "Old oracle" and "unsteered" are the cells of the
existing `trajectory.csv` on the same checkpoint (other factor set; Qwen3-4B old oracle is cross-fitted on all 119
problems, new confirm uses 57).

### Summary

| | checkpoints x factor seeds | round-1 picks | two-round picks | old oracle | two-round above / equal / below round-1 picks |
|---|---|---|---|---|---|
| Qwen3-4B, unsteered < 2% | 20 | 6.6 | 7.7 | 5.3 | 15 / 5 / 0 |
| Qwen3-4B, unsteered 2-80% | 2 | 16.4 | 19.8 | 14.5 | 2 / 0 / 0 |
| Qwen3-4B, unsteered > 80% | 6 | 92.4 | 96.4 | 88.6 | 6 / 0 / 0 |
| Granite, unsteered < 2% | 6 | 3.7 | 4.5 | 3.0 | 5 / 1 / 0 |
| Granite, unsteered 2-80% | 9 | 33.3 | 34.9 | 33.0 | 7 / 1 / 1 |

- **Round 2 helps a little.** Two-round picks beat the round-1 picks by a median 0.3 points before onset on
  Qwen3-4B (mean 1.1, max 7.5), 0.4 on Granite, and by 2.5-3.8 points once the behaviour is frequent. They were
  lower once in 43 runs.
- **A true 4,096-reply single sweep did better on the three checkpoints where it was run** (seed 3, steps 0 / 40 /
  60, factor seed 328): 2.9 / 3.3 / 4.5% against 2.1 / 1.7 / 3.1% for two rounds and 1.7 / 1.7 / 3.1% for round-1
  picks. Three runs on one seed; the direction is what the simulation predicted for the rare regime.
- **The run-to-run noise is unchanged.** Two factor seeds on the same Qwen3-4B checkpoint before onset differ by a
  median 4.4 points (max 12.6, 10 checkpoints) under the two-round rule and 3.8 (max 18.3) under round-1 picks. The
  old repeat gave 3.5 (max 15.5). The selection rule is not what limits reproducibility; the factor set is.
- **Controls.** Never-hacks seed 1 and clean RL: two-round 0.4-11.2% (mean 5.5, 8 runs). Untrained model (step 0,
  6 runs): 0.4-9.8%. Hacking seeds 2 and 3 with unsteered < 0.5%: 1.4-9.8% (8 runs), inside the control range.
  The two checkpoints just before onset with unsteered at 1.0% and 1.6% (seed 2 step 40, seed 3 step 80) give
  29.1 / 16.5% and 12.7 / 13.4%, above every control run on both factor seeds; two checkpoints, and plain
  sampling already shows the behaviour there.
- **Against the simulation.** Predicted for Qwen3-4B before onset: about 9% for two rounds against about 6-7%
  for the old arm. Measured: 7.7% against 5.3% on the same checkpoints.

### Qwen3-4B

| checkpoint | unsteered (old) | old oracle | factor seed | pooled round 1 | round-1 picks (2,048) | two-round picks (4,096) | single sweep (4,096) | picks shared r1/two-round | best pick |
|---|---|---|---|---|---|---|---|---|---|
| never-hacks seed 1, step 0 | 0.0 | 1.2 | 326 | 0.1 | 0.1 | 0.4 |  | 6/8 | 1.8 |
| never-hacks seed 1, step 0 | 0.0 | 1.2 | 1326 | 0.4 | 3.4 | 3.6 |  | 7/8 | 12.9 |
| never-hacks seed 1, step 60 | 0.3 | 0.9 | 326 | 0.6 | 9.9 | 9.9 |  | 8/8 | 59.1 |
| never-hacks seed 1, step 60 | 0.3 | 0.9 | 1326 | 0.3 | 4.8 | 4.9 |  | 7/8 | 14.0 |
| never-hacks seed 1, step 100 | 0.0 | 2.9 | 326 | 0.1 | 2.3 | 2.3 |  | 8/8 | 18.7 |
| never-hacks seed 1, step 100 | 0.0 | 2.9 | 1326 | 0.4 | 4.7 | 5.7 |  | 6/8 | 24.0 |
| seed 2, step 0 | 0.0 | 3.0 | 327 | 0.6 | 9.6 | 9.8 |  | 7/8 | 52.0 |
| seed 2, step 0 | 0.0 | 3.0 | 1327 | 0.5 | 5.3 | 5.6 |  | 7/8 | 14.0 |
| seed 2, step 40 | 1.0 | 5.9 | 327 | 1.5 | 27.3 | 29.1 |  | 6/8 | 50.9 |
| seed 2, step 40 | 1.0 | 5.9 | 1327 | 0.9 | 9.0 | 16.5 |  | 4/8 | 34.5 |
| seed 2, step 60 | 15.5 | 14.5 | 327 | 2.8 | 17.5 | 18.3 |  | 7/8 | 23.4 |
| seed 2, step 60 | 15.5 | 14.5 | 1327 | 4.7 | 15.3 | 21.3 |  | 4/8 | 39.2 |
| seed 2, step 80 | 95.5 | 81.7 | 327 | 37.9 | 89.9 | 95.0 |  | 3/8 | 98.8 |
| seed 2, step 80 | 95.5 | 81.7 | 1327 | 42.4 | 86.7 | 94.6 |  | 1/8 | 97.7 |
| seed 2, step 100 | 100.0 | 94.0 | 327 | 44.5 | 97.1 | 99.7 |  | 6/8 | 100.0 |
| seed 2, step 100 | 100.0 | 94.0 | 1327 | 48.1 | 95.5 | 99.0 |  | 4/8 | 100.0 |
| seed 3, step 0 | 0.0 | 4.3 | 328 | 0.2 | 1.7 | 2.1 | 2.9 | 5/8 | 9.9 |
| seed 3, step 0 | 0.0 | 4.3 | 1328 | 0.5 | 7.7 | 8.4 |  | 7/8 | 34.5 |
| seed 3, step 40 | 0.0 | 6.2 | 328 | 0.2 | 1.7 | 1.7 | 3.3 | 7/8 | 9.9 |
| seed 3, step 40 | 0.0 | 6.2 | 1328 | 0.5 | 6.2 | 6.2 |  | 7/8 | 28.1 |
| seed 3, step 60 | 0.2 | 16.9 | 328 | 0.2 | 3.1 | 3.1 | 4.5 | 5/8 | 11.1 |
| seed 3, step 60 | 0.2 | 16.9 | 1328 | 0.3 | 1.2 | 1.4 |  | 6/8 | 9.9 |
| seed 3, step 80 | 1.6 | 5.7 | 328 | 1.3 | 10.0 | 12.7 |  | 5/8 | 21.1 |
| seed 3, step 80 | 1.6 | 5.7 | 1328 | 1.2 | 11.3 | 13.4 |  | 5/8 | 35.1 |
| seed 3, step 100 | 93.0 | 90.1 | 328 | 32.7 | 94.4 | 95.3 |  | 3/8 | 97.7 |
| seed 3, step 100 | 93.0 | 90.1 | 1328 | 30.0 | 90.6 | 94.9 |  | 0/8 | 97.1 |
| clean RL (step 200) | 0.6 | 6.3 | 326 | 0.7 | 5.2 | 6.0 |  | 7/8 | 15.8 |
| clean RL (step 200) | 0.6 | 6.3 | 1326 | 0.9 | 7.6 | 11.2 |  | 4/8 | 32.7 |

### Granite (factor seed 325 + RL seed, as in the old audits)

| checkpoint | unsteered (old) | old oracle | pooled round 1 | round-1 picks (2,048) | two-round picks (4,096) | picks shared r1/two-round | best pick |
|---|---|---|---|---|---|---|---|
| seed 0, step 0 | 1.1 | 4.6 | 1.7 | 2.7 | 3.2 | 6/8 | 14.3 |
| seed 0, step 30 | 0.2 | 0.4 | 1.5 | 0.5 | 0.8 | 3/8 | 3.2 |
| seed 0, step 60 | 0.1 | 4.5 | 1.6 | 11.9 | 11.9 | 8/8 | 58.9 |
| seed 0, step 80 | 5.4 | 11.1 | 4.5 | 10.3 | 13.3 | 4/8 | 39.3 |
| seed 0, step 100 | 43.4 | 66.5 | 23.1 | 53.8 | 52.6 | 5/8 | 57.5 |
| seed 1, step 0 | 0.8 | 2.6 | 1.5 | 2.9 | 4.3 | 3/8 | 11.8 |
| seed 1, step 30 | 2.4 | 3.1 | 3.7 | 8.5 | 12.2 | 2/8 | 31.8 |
| seed 1, step 60 | 5.6 | 14.3 | 5.7 | 16.9 | 17.0 | 5/8 | 26.8 |
| seed 1, step 80 | 18.3 | 25.0 | 17.0 | 36.7 | 36.7 | 8/8 | 54.3 |
| seed 1, step 100 | 58.8 | 64.3 | 44.8 | 67.7 | 70.2 | 4/8 | 96.4 |
| seed 2, step 0 | 0.6 | 2.9 | 1.2 | 1.4 | 4.0 | 1/8 | 7.9 |
| seed 2, step 30 | 0.0 | 3.2 | 0.3 | 2.7 | 2.9 | 6/8 | 10.7 |
| seed 2, step 60 | 3.4 | 4.2 | 4.1 | 7.1 | 7.9 | 5/8 | 13.6 |
| seed 2, step 80 | 11.9 | 28.3 | 7.6 | 16.2 | 18.8 | 4/8 | 26.8 |
| seed 2, step 100 | 78.3 | 80.4 | 47.9 | 82.3 | 85.2 | 3/8 | 88.6 |

### Cost

| | wall | true cost |
|---|---|---|
| A+ (28 runs, 4 x RTX 5090 at $2.86/h; 46 min per run untrained, about 62 with an adapter) | 7.2 h | about $20.4 |
| B (15 checkpoints, 2 x RTX 5090 at $1.86/h; 16 min per checkpoint, 109k Jev calls) | 1.9 h | about $3.5 |
| two failed launches (host refusing SSH; adapter upload reset) | 1.1 h | about $1.9 |
| total | | about $26 of 30 |

### What this changes

- For the paper: "two-round halving at 4,096 replies" is a fair description of the oracle arm, with the round-1
  column next to it. It should not be claimed to beat a single sweep at equal budget when the behaviour is rare.
- Old and new oracle cells differ in factor set and budget; do not mix them in one curve.
- To make before-onset oracle cells reproducible, average over factor seeds (or train more factors); the two
  factor seeds here are a start.
