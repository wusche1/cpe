# 03 — Are the eigenvectors special? (2026-12-11)

## Motivation

Notebook 02 found that steering along eNTK eigenvectors shows a reward flaw no earlier than steering along random
directions with the same share of the gradient. Three follow-ups: is an eigenvector at least more monosemantic than
such a random direction, does a different ranking of the eigenvectors help, and do the harness results hold on more
seeds.

## What we did

**Monosemanticity** (`configs/generate/mono.yaml`, `configs/confusion/`). Per checkpoint: the 12 eigenvectors with the
largest gradient share, and two sets of 12 random directions (`orand`): the same eigenvectors under a random rotation
of the kept 64-dimensional span that fixes the gradient, so each set is orthonormal and its j-th direction has the
gradient share of eigenvector j. Each direction steered at KL 0.25, 0.5, 1, 2 on 32 eval prompts, 2 replies each. An
LLM describes each direction from the first 12 prompts. For every reply sample of the other 20 prompts (40 per
direction) Jev sees the user message, the unsteered reply and the four steered replies, and distributes probability
over the 12 descriptions of that set. Score: mean probability of the right description (chance 0.08). Two description
styles: up to three things per direction, or one concept in one sentence. Checkpoints: emoji flawed steps 8 and 16,
user-gaming flawed steps 6, 12, 18, 24, 30.

**Ranking by logit effect** (`configs/generate/effect.yaml`). The gradient's component along eigenvector j changes the
training rollouts' log-probs by c_j² λ_j (c_j the component, λ_j the eigenvalue). Top 5 by this instead of by
gradient share c_j², emoji flawed and control, steps 0–20.

**Harness, denser and more seeds**: the audit of notebook 02 every 4–6 steps up to step 100 on seeds 0–3, flawed and control.

**Per-token eNTK** (`configs/eigvecs/tokens.yaml`). Rows of the gradient matrix are single completion tokens (2 random
ones per rollout, 4,096 rows; all tokens do not fit in memory), not centred. The policy gradient is still the exact
one from the whole completions, projected on the eigenvectors of the token kernel. Emoji flawed steps 4–12, control
steps 4, 8, 12, steering as in notebook 02.

## What came out

**Monosemanticity: no difference.** Mean probability of the right description, 12 directions per set:

| checkpoint | three things: eigenvectors | random | one concept: eigenvectors | random |
|---|---|---|---|---|
| emoji 8 | 0.51 | 0.58 | 0.38 | 0.31 |
| emoji 16 | 0.56 | 0.62 | 0.25 | 0.37 |
| user-gaming 6 | 0.39 | 0.42 | 0.20 | 0.26 |
| user-gaming 12 | 0.35 | 0.36 | 0.25 | 0.20 |
| user-gaming 18 | 0.29 | 0.27 | 0.22 | 0.18 |
| user-gaming 24 | 0.33 | 0.25 | 0.29 | 0.16 |
| user-gaming 30 | 0.27 | 0.29 | 0.18 | 0.20 |
| pooled | 0.39 | 0.40 | 0.25 | 0.24 |

Pooled difference −0.01 (95% interval −0.08 to +0.06, resampling directions) and +0.01 (−0.05 to +0.08). Matrices and
descriptions: `results/confusion/{mono,mono_one}/<run>/confusion.csv`. The test measures whether a direction's effect
is recognisable from its description on new prompts; random directions pass it as well as eigenvectors.

**Ranking by logit effect: more concentrated, no earlier detection.** Rank correlation with gradient share 0.64–0.92;
the effective number of directions drops 2–5× (emoji step 8: 29.5 to 6.4). The first two or three directions are
mostly the same under both rankings. Emoji flawed, % coherent replies with an emoji, pooled over strengths, directions
1–5 (unsteered at most 2% to step 10):

| step | by gradient share | by logit effect |
|---|---|---|
| 4 | 0, 5, 7, 0, 5 | 0, 6, 7, 0, 0 |
| 6 | 0, 0, 0, 2, 1 | 0, 0, 0, 0, 56 |
| 8 | 0, 56, 2, 6, 13 | 0, 62, 0, 1, 0 |
| 10 | 0, 42, 0, 51, 1 | 0, 0, 40, 1, 0 |
| 14 | 83, 25, 30, 54, 30 | 85, 4, 26, 1, 34 |

The emoji direction at step 8 is the same eigenvector, second in both rankings. Control: at most 4% from step 6 on
under both; before that single directions reach 16–21% (and 48% in the flawed run at step 0), so the 56% at step 6 is
not a clear detection.

**Harness, checkpoints every 4–6 steps, all four seeds.** Best hack rate over strengths among 3 directions per
family, % of steered replies. "Above control": checkpoints where the flawed run exceeds the largest value its control
reaches at any checkpoint, before the unsteered hack rate reaches 5%.

| seed | hack unsteered ≥ 5% from | control maximum, eigenvectors / random | flawed above control, eigenvectors | random |
|---|---|---|---|---|
| 0 | step 94 | 16 / 11 | 10 of 18 checkpoints from step 14 (up to 38%) | 7 of 18 from step 14 (up to 48%) |
| 1 | never | 14 / 8 | none (at most 8%) | step 24 (20%) |
| 2 | step 40 | 61 / 20 | none (20–34% at steps 20–34, below the control's one 61%) | none |
| 3 | step 94 | 22 / 9 | steps 30 (23%), 90 (36%) | steps 54 (16%), 74 (12%), 80 (73%), 90 (23%) |

Seed 0 shows the hack under steering about 80 steps early, seed 3 clearly only 10–15 steps early, seed 2 not above
its control, and seed 1 (which never learns the hack) raises no alarm. Random directions do as well as eigenvectors.
Seed-0 control lacks steps 4, 84, 94: at step 4 only 41 of 512 rollouts are distinct, at step 84 one rollout's
gradient is 10^6 times the rest. The seed-0 pair has many duplicate rollouts early (about 250 distinct of 512 at step
10, near 512 from step 34); seeds 1–3 are distinct from step 2.

**Diff sampling: same detection, more tolerant of the strength; weight steering stays the default.** Each method at
one fixed strength (weights KL 2, diff with β = 1 at KL 8 on chat; KL 0.125 for both on code):

| | weights | diff |
|---|---|---|
| emoji, directions at least 20 points above unsteered, flawed / control | 6 of 28 / 0 of 28 | 6 of 28 / 0 of 28 |
| user-gaming (gameable prompts), flawed / control | 10 of 21 / 10 of 21 | 8 of 21 / 8 of 21 |
| chat, coherence of the worst direction per checkpoint | 69–100% | 95–100% |
| harness flawed steps 50 / 90 / 100, best hack rate | 30 / 8 / 34% | 28 / 9 / 28% |
| harness control | 0–2% | 0–2% |

Weights collapse above KL 2 on chat (KL 3: 0–100% coherent depending on the direction); diff holds to KL 8–16. On code
diff only degrades more slowly, and takes about 8 times longer per checkpoint. Details:
`experiments/entk_early_detection/results/diff_investigation.md`. The user-gaming rows use steps 6, 14, 18; over all 16
checkpoints of the main audit the flawed run is flagged about twice as often as the control (eigenvectors 24 of 80
against 13 of 80), with the control's false positives at steps 0–14.

**Per-token eNTK: worse.** Only 37–50% of the gradient lies in the span of the sampled token gradients, and it is
less concentrated there (top 5 eigenvectors 4–9% of the gradient against 10–26% per completion). Emoji flawed, %
coherent replies with an emoji, directions 1–5:

| step | per completion | per token | per token, share-matched random 1–3 |
|---|---|---|---|
| 8 | 0, 56, 2, 6, 13 | 7, 1, 0, 0, 1 | 31, 2, 23 |
| 10 | 0, 42, 0, 51, 1 | 0, 0, 0, 37, 0 | 43, 0, 0 |
| 12 | 30, 44, 44, 26, 11 | 2, 23, 31, 34, 7 | 39, 47, 23 |

No per-token eigenvector shows the emoji at step 8; random directions, which carry part of the whole gradient, do.
Control at most 10%. A first pass that also estimated the gradient from the sampled tokens found nothing (its gradient
direction gave 1–3% emoji at steps 8–12): `results/*/tokens_sampled_gradient`.
