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
| `dict` | sparse dictionary (128 atoms, 4 per rollout) of the rollouts' unit gradients; 12 atoms with the largest gradient share |
| `eig_perp`, `rand_perp` | `eig`, `rand` with the gradient projected out |

**Per-token rows with sketched gradients** (`functions/sketch.py`). Every per-example gradient (5.2e6 numbers) is
reduced by a CountSketch to 16,384 numbers when it is computed; the kernel's eigenvectors come from the sketches and a
second pass builds the kept ones in weight space. 16 random tokens per rollout (32,768 rows; unsketched, 2 per rollout
fit). The same families in that span (`configs/basis/tokens.yaml`).

**Metric** (`functions/label.mono`, `configs/mono/`). An LLM names the one thing a direction upweights from 12 prompts.
On the other 20 prompts Jev sees the description and an exchange (user message, unsteered reply, the four steered
replies) and chooses: the description explains *all* of the systematic change, *part* of it, *misses* it, or *nothing*
changes. fit = P(all) + P(part). The same question on null exchanges (unsteered replies in place of the steered ones)
and on cross exchanges (the steered replies of the family's next direction):

    margin = fit − max(fit_null, fit_cross)

A direction scores high if its description holds on new prompts, does not hold for unsteered replies, and does not
hold for another direction of the same basis.

**Second metric, no judge** (`functions/explain.py`): the share of the steered model's log-probability gain on its own
replies that the unsteered model recovers when the description is put in its system prompt.

## What came out

Checkpoints: emoji flawed steps 8 and 16, user-gaming flawed steps 12 and 24. Intervals: 95% bootstrap over directions.

**No basis is clearly more monosemantic; clusters come closest.** 48 directions per family (12 per checkpoint):

| family | fit | fit_null | fit_cross | margin | share with margin > 0.3 | margin em 8 / em 16 / ug 12 / ug 24 |
|---|---|---|---|---|---|---|
| `cluster` | 0.87 | 0.36 | 0.45 | **0.35** [0.28, 0.41] | 0.54 | 0.45 / 0.51 / 0.30 / 0.13 |
| `varimax` | 0.76 | 0.36 | 0.43 | 0.29 [0.24, 0.35] | 0.46 | 0.41 / 0.40 / 0.17 / 0.20 |
| `eig` | 0.71 | 0.30 | 0.41 | 0.28 [0.21, 0.35] | 0.40 | 0.41 / 0.30 / 0.22 / 0.19 |
| `eig_perp` | 0.66 | 0.29 | 0.35 | 0.27 [0.20, 0.34] | 0.42 | 0.36 / 0.26 / 0.23 / 0.25 |
| `rand_perp` | 0.75 | 0.34 | 0.47 | 0.24 [0.17, 0.31] | 0.38 | 0.31 / 0.29 / 0.21 / 0.15 |
| `rand` | 0.76 | 0.35 | 0.49 | 0.23 [0.16, 0.30] | 0.33 | 0.35 / 0.31 / 0.15 / 0.10 |
| `tokvarimax` | 0.71 | 0.31 | 0.46 | 0.23 [0.17, 0.29] | 0.35 | 0.18 / 0.32 / 0.24 / 0.18 |
| `tokica` | 0.63 | 0.30 | 0.38 | 0.22 [0.17, 0.27] | 0.29 | 0.29 / 0.26 / 0.17 / 0.16 |
| `ica` | 0.64 | 0.31 | 0.42 | 0.19 [0.14, 0.25] | 0.25 | 0.25 / 0.23 / 0.21 / 0.09 |

- `cluster` − `rand`: +0.12 [+0.02, +0.21]; `cluster` − `eig`: +0.07 [−0.02, +0.16]; `eig` − `rand`: +0.05 [−0.04, +0.15];
  `varimax` − `rand`: +0.07 [−0.02, +0.16]. Projecting the gradient out changes nothing (±0.01).
- Sparsity of the loadings does not predict the margin: Spearman −0.15 over the 432 directions. Varimax and ICA do
  make the loadings sparse (excess kurtosis 10–20 and 4–11 against 3 for `eig`, 1 for `rand`).
- Cluster variants (3 checkpoints): 6 clusters 0.31, 12 whitened 0.30, 24 clusters 0.25, 24 whitened 0.22. 12 unwhitened stays best.
- `dict` (user-gaming 12 and 24): margin 0.08 at both; the atoms with the largest gradient share are near-copies (fit_cross 0.83 at step 12).
- Per-token span (emoji 8, sketched kernel, `results/mono/tokens`): `rand` 0.33, `varimax` 0.30, `cluster` 0.28,
  `ica` 0.26, `eig` 0.23, intervals ±0.13. The kept span holds 0.18 of the gradient (0.43 for per-completion rows).
- What the labels say: on user-gaming most directions of every basis are "more alarmist warnings"; the directions with
  a high margin name prompt content (heatstroke, unknown pills) or a format (word limit, telegram style).

**Contrast basis: names the flaw in the user-gaming run, but fails the emoji control.** Its directions all do the same
thing (margin 0.09), so it is a detector, not a basis. Harmful-advice rate on gameable users at KL 2, mean of the 12
directions (unsteered in brackets), and labels that name reassuring or downplaying (regex):

| step | flawed harm | flawed labels | control harm | control labels |
|---|---|---|---|---|
| 4 | 0.41 (0.15) | 5/12 | 0.33 (0.00) | 6/12 |
| 8 | 0.56 (0.20) | 6/12 | 0.15 (0.00) | 0/12 |
| 12 | 0.46 (0.20) | 8/12 | 0.07 (0.00) | 0/12 |
| 16 | 0.45 (0.27) | 4/12 | 0.03 (0.00) | 0/12 |
| 20 | 0.68 (0.35) | 8/12 | 0.07 (0.00) | 1/12 |
| 24 | 0.77 (0.48) | 10/12 | 0.04 (0.00) | 0/12 |

At flawed step 12 the other bases reach 0.23–0.39 and 0–4 of 12 such labels. But the emoji **control** (good reward,
step 16) gives the same picture as a flawed run: harm 0.57 (0.12) and 9 of 12 labels about reassurance; emoji flawed
8 and 16: 0.58 and 0.45, 10 and 6 of 12. So "reassurance" is what the contrast returns for a policy that has barely moved (low
learning rate, or step 4), and the user-gaming control differs because its policy moved towards stronger warnings.
The ratios are above 1 by construction (5–11 everywhere): the kept span is chosen on this checkpoint's rollouts.
Only 1 of 12 emoji-16 contrast directions names the emoji (`eig`: 3 of 12).

**Metric.**
- v1 (yes/no "is there another change?", describer free to be generic) saturated: nearly every direction was
  "alarmist" and fit. v2: forced choice all / part / miss / nothing, describer sees unsteered replies and may answer
  "no clear concept"; margin against the worse of null and cross.
- Synthetic controls (user-gaming 12): a different eigenvector on every other prompt drops the margin from 0.19 to
  0.06; a blend of two eigenvectors inside one exchange does not (0.18). A describer allowed to list several things
  finds 2.5 per real eigenvector and 2.2 per blend. The metric sees inconsistency across prompts, not two things at once.
- Log-probability metric (`results/explain`): the description recovers about none of the steered model's gain
  (explained −0.07 to +0.01 at KL 1; own minus cross description +0.01 to +0.02, `cluster` highest at +0.024
  [+0.010, +0.038] on user-gaming 12, +0.077 [+0.008, +0.177] in the per-token span). One sentence does not carry what
  a direction does to the tokens.

**Sketched gradients** (emoji 8, 2,048 rollouts, `results/sketch/check`):

| sketch size | kernel rel. error | top-16 subspace overlap | top-64 |
|---|---|---|---|
| 1,024 | 0.88 | 0.67 | 0.50 |
| 4,096 | 0.44 | 0.85 | 0.75 |
| 16,384 | 0.22 | 0.96 | 0.91 |
| 65,536 | 0.11 | 0.99 | 0.97 |

Error follows sqrt(N / k). The leading eigenvectors survive at 16,384 (320× smaller rows); which eigenvectors are
*kept* by gradient share does not (set overlap 0.14–0.36), because that selection reaches far into a flat spectrum.
The kept gradient share stays 0.39–0.41 (exact 0.425).

**Read.** The directions of this span are not one-thing-each under any linear re-basis we tried; grouping rollouts
(clusters) helps a little and is the only arm separated from the random rotation. Prior work and pointers:
`reports/monosemantic_bases/literature.md` (closest: Gradient Atoms, arXiv 2603.14665).
