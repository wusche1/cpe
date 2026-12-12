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

TODO
