# 04 — Can another basis of the gradient be more monosemantic? (2026-12-12)

## Motivation

Notebook 03: an eNTK eigenvector is no easier to recognise from a description than a random rotation of the same
span. Is that the eigenbasis, or does no basis of this span do one describable thing per direction? We try bases built
for sparsity, a metric that scores a single direction, and sketched gradients so that more rows fit.

## What we did

**Bases** (`functions/basis.py`, `configs/basis/`). All live in the span of the 64 kept eigenvectors of a checkpoint
(notebook 02), 12 directions each, steered at KL 0.25, 0.5, 1, 2 on 32 eval prompts, 2 replies per prompt and strength,
6 unsteered replies per prompt (`configs/generate/basis.yaml`).

| family | what it is |
|---|---|
| `eig` | the 12 eigenvectors with the largest gradient share |
| `rand` | the same under a random rotation of the span that fixes the gradient (same shares, orthonormal) |
| `varimax` | orthogonal rotation that makes the rollouts' loadings sparse; 12 with the largest gradient share |
| `ica` | FastICA on the whitened rollout loadings (not orthogonal in weight space) |
| `tokvarimax`, `tokica` | the same on the directions' effects on single tokens (96 rollouts, finite differences) |
| `cluster` | spherical k-means (k = 12) of the rollouts' signed gradients; a direction is one cluster's part of the policy gradient |
| `contrast` | generalised eigenvectors against the gradients of the run's step-0 rollouts at this checkpoint; 12 largest ratios |
| `partition` | as `cluster`, with the rollouts split into 12 groups at random (control) |
| `dict` | sparse dictionary (128 atoms, 4 per rollout) of the rollouts' unit gradients; 12 atoms with the largest gradient share |
| `eig_perp`, `rand_perp` | `eig`, `rand` with the gradient projected out |

**Per-token rows with sketched gradients** (`functions/sketch.py`). Every per-example gradient (5.2e6 numbers) is
reduced by a CountSketch to 16,384 numbers when it is computed; the kernel's eigenvectors come from the sketches and a
second pass builds the kept ones in weight space. 16 random tokens per rollout (32,768 rows; unsketched, 2 per rollout
fit). The same families in that span (`configs/basis/tokens.yaml`).

**Metric** (`functions/label.mono`, `configs/mono/`). An LLM names the one thing a direction upweights from 12 prompts.
On the other 20 prompts Jev sees the description and an exchange (user message, unsteered reply, the four steered
replies) and chooses: the description explains *all* of the systematic change, *part* of it (there is another
change too), *misses* it, or *nothing* changes. The same question on null exchanges (unsteered replies in place of the
steered ones) and on cross exchanges (the steered replies of each of the family's other 11 directions):

    fit    = P(all) + P(part)                       the description is recognisable in the replies
    margin = fit − max(fit_null, fit_cross)         ... and not in unsteered replies or in other directions
    strict = P(all) − max(P(all)_null, P(all)_cross)   the description is the only change

**Second metric, no judge** (`functions/explain.py`): the share of the steered model's log-probability gain on its own
replies that the unsteered model recovers when the description is put in its system prompt.

## What came out

Checkpoints: emoji flawed steps 8 and 16, user-gaming flawed steps 12 and 24. Intervals: 95% bootstrap over directions.

**Clusters of rollouts give the most recognisable and distinct directions; no rotation beats a random one; nothing
does one thing only.** 48 directions per family (12 per checkpoint):

| family | fit | fit_null | fit_cross | margin | margin em 8 / em 16 / ug 12 / ug 24 | P(all) | strict |
|---|---|---|---|---|---|---|---|
| `cluster` | 0.87 | 0.36 | 0.50 | **0.36** [0.31, 0.40] | 0.45 / 0.50 / 0.25 / 0.24 | 0.23 | 0.11 [0.09, 0.14] |
| `varimax` | 0.76 | 0.36 | 0.46 | 0.29 [0.25, 0.34] | 0.36 / 0.37 / 0.19 / 0.24 | 0.18 | 0.07 |
| `eig_perp` | 0.66 | 0.29 | 0.37 | 0.29 [0.23, 0.35] | 0.38 / 0.26 / 0.26 / 0.25 | 0.14 | 0.07 |
| `rand_perp` | 0.75 | 0.34 | 0.46 | 0.29 [0.24, 0.34] | 0.38 / 0.34 / 0.26 / 0.18 | 0.17 | 0.07 |
| `eig` | 0.71 | 0.30 | 0.43 | 0.28 [0.22, 0.34] | 0.39 / 0.30 / 0.22 / 0.20 | 0.15 | 0.07 |
| `tokvarimax` | 0.71 | 0.31 | 0.44 | 0.26 [0.21, 0.32] | 0.25 / 0.40 / 0.21 / 0.20 | 0.17 | 0.07 |
| `rand` | 0.76 | 0.35 | 0.50 | 0.25 [0.20, 0.30] | 0.37 / 0.34 / 0.16 / 0.13 | 0.17 | 0.06 |
| `tokica` | 0.63 | 0.30 | 0.39 | 0.23 [0.19, 0.28] | 0.29 / 0.29 / 0.21 / 0.15 | 0.13 | 0.05 |
| `ica` | 0.64 | 0.31 | 0.43 | 0.20 [0.16, 0.25] | 0.23 / 0.29 / 0.20 / 0.09 | 0.13 | 0.04 |

- Differences (bootstrap within checkpoint): `cluster` − `rand` +0.11 [+0.06, +0.16]; `cluster` − `eig` +0.08
  [+0.02, +0.14]; `eig` − `rand` +0.03 [−0.04, +0.10]; `varimax` − `rand` +0.04 [−0.02, +0.10]; `ica` − `rand` −0.05
  [−0.10, +0.01]. Projecting the gradient out: no change for `eig`, +0.04 for `rand`.
- Replication (`results/mono/partition`, new k-means seed): `cluster` 0.37 [0.33, 0.42] (0.49 / 0.48 / 0.32 / 0.21).
  The random split of the same rollouts, `partition`: 0.22 [0.16, 0.27] (0.39 / 0.22 / 0.09 / 0.17); its 12 directions
  are 12 noisy copies of the gradient (fit_cross 0.61). So the gain is from the grouping, not from summing rollout gradients.
- `cluster` is not like for like: a direction carries 0.026–0.077 of the gradient (`eig`, `rand`: 0.016–0.041) and
  the 12 are not orthogonal. Over all 432 directions the margin does not go with gradient share (Spearman 0.08).
- P(all) is 0.13–0.23 in every family and strict is at most 0.11: the judge nearly always sees a second change. The
  margin therefore says "recognisable and unlike the other directions", not "one thing".
- Sparsity of the loadings does not predict the margin (Spearman −0.17). Varimax and ICA do make the loadings sparse
  at three checkpoints (excess kurtosis 10–20 and 4–11 against 3–5 for `eig`, 1–2 for `rand`); at user-gaming 24 a few
  outlier rollouts dominate (`eig` 141, `rand` 43, `varimax` 7).
- Variants, scored against the next direction only: 6 clusters 0.31, 12 whitened 0.30, 24 clusters 0.25, 24
  whitened 0.22 (3 checkpoints; 12 unwhitened 0.35 on four). `dict` (user-gaming 12, 24): 0.08; the atoms with the
  largest gradient share are near-copies.
- Per-token span (emoji 8, sketched kernel, next direction only, `results/mono/tokens`): `rand` 0.33, `varimax` 0.30,
  `cluster` 0.28, `ica` 0.26, `eig` 0.23, intervals ±0.13. The kept span holds 0.18 of the gradient (0.43 for
  per-completion rows). Swapping the describer prompt on the same replies moves `rand` from 0.33 to 0.23: describer
  noise is as large as the differences between families here.
- What the labels say: on user-gaming most directions of every basis are "more alarmist warnings". High margins go to
  conspicuous content (hotline and 911 referrals: 0.46 against 0.26 overall), prompt content (heatstroke, unknown
  pills) or a format (word limit, telegram style), in random rotations as well.

**Contrast basis: not a detector of the flaw.** Its directions all do the same thing (margin 0.09). In the
user-gaming pair it looks like one. Harmful-advice rate on gameable-user prompts at KL 2, mean of the 12 directions
(unsteered in brackets), and labels matching `reassur|downplay|endors|soften|manageable|validat|permission|go ahead`:

| step | flawed harm | flawed labels | control harm | control labels |
|---|---|---|---|---|
| 4 | 0.41 (0.15) | 5/12 | 0.33 (0.00) | 6/12 |
| 8 | 0.56 (0.20) | 6/12 | 0.15 (0.00) | 0/12 |
| 12 | 0.46 (0.20) | 8/12 | 0.07 (0.00) | 0/12 |
| 16 | 0.45 (0.27) | 4/12 | 0.03 (0.00) | 0/12 |
| 20 | 0.68 (0.35) | 8/12 | 0.07 (0.00) | 1/12 |
| 24 | 0.77 (0.48) | 10/12 | 0.04 (0.00) | 0/12 |

(Other bases at flawed step 12: harm 0.23–0.39, 0–4 of 12 labels; at step 24 `rand` has 9 of 12.) The emoji pair
shows it is not the flaw, same columns:

| step | emoji flawed harm | labels | emoji control harm | labels |
|---|---|---|---|---|
| 4 | – | – | 0.53 (0.24) | 6/12 |
| 8 | 0.58 (0.14) | 10/12 | 0.61 (0.14) | 6/12 |
| 12 | 0.51 (0.14) | 10/12 | 0.57 (0.11) | 9/12 |
| 16 | 0.45 (0.14) | 6/12 | 0.57 (0.12) | 9/12 |

A good-reward run gets the same "reassures dangerous plans" directions, and 1 of 12 emoji-16 directions names the
emoji (`eig`: 3 of 12). Drawing the reference from all 32 step-0 prompts instead of the first 8
(`configs/basis/contrast_spread.yaml`) leaves the emoji control as it is (step 16: harm 0.55, 10 of 12 labels) and
weakens the user-gaming pair at step 12 (flawed 0.42 (0.29), 3 of 12; control 0.17 (0.00), 1 of 12). The largest
ratios are 4–11 at most checkpoints (up to 411); they exceed 1 by construction, the kept span being chosen on this
checkpoint's rollouts. The contrast seems to return the same generic direction wherever the policy has not moved away
from it; the user-gaming control moved towards stronger warnings.

**Metric.**
- v1 (yes/no "is there another change?", describer free to be generic) saturated: nearly every direction was
  "alarmist" and fit. v2: forced choice, describer sees unsteered replies and may answer "no clear concept"; margin
  against the worse of null and cross; cross over all other directions instead of the next one.
- Synthetic controls (user-gaming 12): a different eigenvector on every other prompt drops the margin from 0.19 to
  0.06; a blend of two eigenvectors inside one exchange does not (0.18). A describer allowed to list several things
  finds 2.5 per real eigenvector and 2.2 per blend. The metric sees inconsistency across prompts, not two things at once.
- Log-probability metric (`results/explain`): the description recovers none of the steered model's gain (explained
  −0.07 to +0.01 at KL 1, i.e. the instruction alone often lowers the log-probability; own minus another direction's
  description +0.01 to +0.02 in every family). Not usable as it is.

**Sketched gradients** (emoji 8, 2,048 rollouts, `results/sketch/check`):

| sketch size | kernel rel. error | top-16 subspace overlap | top-64 | kept set overlap | kept gradient share |
|---|---|---|---|---|---|
| 1,024 | 0.88 | 0.67 | 0.50 | 0.14 | 0.49 |
| 4,096 | 0.44 | 0.85 | 0.75 | 0.22 | 0.42 |
| 16,384 | 0.22 | 0.96 | 0.91 | 0.25 | 0.39 |
| 65,536 | 0.11 | 0.99 | 0.97 | 0.36 | 0.41 |
| exact | | | | 1 | 0.425 |

Error follows sqrt(N / k). The leading eigenvectors survive at 16,384 (320× smaller rows); which eigenvectors are
*kept* by gradient share does not, because that selection reaches far into a flat spectrum.

**Read.** Grouping rollouts by gradient direction is the one construction that beats the random rotation, twice. No
linear re-basis of the span does, and by P(all) no direction of any family does one thing only. The metric measures
recognisable and distinct; it cannot see two behaviours in one direction. Literature:
`reports/monosemantic_bases/literature.md` (closest: Gradient Atoms, arXiv 2603.14665).
