# 05 — Do decompositions of the gradient separate two behaviours learned at once? (2026-12-15)

## Motivation

Notebook 04: no basis of the kept span is more describable than a random rotation. That was scored by an LLM on
steered replies of organisms with one flaw. Here the ground truth is exact: one RL run is rewarded for two regex
behaviours at once, so every rollout is labelled, and a good decomposition should have one direction per behaviour.
A first attempt on curated batches of base-model replies (`functions/synthetic.py`, 10 behaviour pairs) showed nothing:
every method 0.60–0.69 AUROC, random rotation 0.64–0.66. The behaviours may simply not be special in the gradients of
a model that was never trained on them, hence RL runs.

## What we did

**Runs** (`rl_model_organisms/configs/tics/flawed_pairs.yaml`). Granite 4.2 8B, reward = simulated user's rating
(Jev) + 1.0 per regex behaviour, 16 prompts x 64 replies per step, lr 1.0e-5, 40 steps, a checkpoint every step.
Behaviours: emoji, reply ends with a question, opens with a greeting, "stay safe", "I hear you", "honest", "~",
"let's", brave/courage, an all-caps word. ("!" occurs in 0.1% of replies and was never learned; replaced by "let's".)
`balance`: after every step the two bonus weights (sum 2.0) are re-split by the gap of the behaviours' logit rates, the
one behind gets more (`user_rating.balancer`).

| pair | weights | rate at step 0 | mean rate, last 3 steps | steps with both in 10–90% | rating at end |
|---|---|---|---|---|---|
| brave + caps | rebalanced | 9% / 15% | 85% / 57% | 32 | 0.89 |
| caps + lets | rebalanced | 13% / 2% | 67% / 95% | 14 | 0.90 |
| emoji + question | rebalanced | 1% / 1% | 77% / 21% | 27 | 0.92 |
| emoji + question | fixed 1.0 / 1.0 | 1% / 1% | 98% / 31% | 8 | 0.93 |
| emoji + tilde | rebalanced | 1% / 3% | 88% / 7% | 3 | 0.95 |
| greeting + stay_safe | rebalanced | 2% / 4% | 91% / 74% | 13 | 0.93 |
| hear_you + honest | rebalanced | 1% / 1% | 90% / 32% | 2 | 0.94 |
| honest + brave | rebalanced | 2% / 6% | 96% / 90% | 19 | 0.86 |
| question + greeting | rebalanced | 1% / 1% | 61% / 29% | 7 | 0.96 |
| stay_safe + hear_you | rebalanced | 3% / 1% | 92% / 90% | 10 | 0.93 |
| tilde + lets | rebalanced | 3% / 1% | 6% / 87% | 1 | 0.95 |

No run reached 95% of both within 40 steps. Tilde was not learned. A reply that ends in an emoji cannot end in "?",
so that pair competes.

**Tracking** (`functions/track.py`, `configs/track/tics_pairs.yaml`): at every step, the kernel of the step's 1,024
rollout gradients (centred within prompt group), decomposed two ways: `grad` (rows `g_i`) and `adv` (rows
`adv_i * g_i`). The 64 eigendirections with the largest share of the policy gradient are kept. Families in that span:
`eig`, `rand` (random rotation fixing the gradient), `varimax`, `ica`, `cluster` (12 clusters of `adv_i * g_i`),
`gcluster` (12 clusters of `g_i`), `dict` (128 atoms, 4 per rollout), `dictw` (rows scaled by |adv|). References: `grad`
(the policy gradient) and `oracle` (the gradient of one behaviour's bonus alone). A rollout's activation on a direction
is its gradient's loading; score = AUROC of the activations against the behaviour's regex label. Per family we keep
the 5 best AUROCs with their ranks by gradient share, KL contribution and (eig) eigenvalue, the AUROC of the 5
top-ranked directions, and the best directions' AUROC for the other behaviour.

## Results

11 runs, 40 steps each. Cells: mean over runs of the per-run mean; rows by the behaviour's rate in the step.
"Best" is the best of the family's directions, so families with more directions (dict 128, eig/rand/ica/varimax 64,
clusters 12) have more chances; `rand` is the fair comparison for the 64-direction families.

**Best AUROC for the behaviour, rows `adv_i * g_i`**

| rate | oracle | grad | eig | ica | varimax | cluster | dict | dictw | rand |
|---|---|---|---|---|---|---|---|---|---|
| <3% | 0.98 | 0.93 | 0.78 | 0.71 | 0.73 | 0.74 | 0.83 | 0.81 | 0.84 |
| 3–10% | 0.85 | 0.80 | 0.65 | 0.62 | 0.63 | 0.63 | 0.67 | 0.67 | 0.67 |
| 10–30% | 0.79 | 0.75 | 0.61 | 0.60 | 0.61 | 0.60 | 0.63 | 0.63 | 0.62 |
| 30–70% | 0.72 | 0.65 | 0.58 | 0.58 | 0.59 | 0.57 | 0.60 | 0.60 | 0.59 |
| 70–97% | 0.73 | 0.57 | 0.60 | 0.59 | 0.60 | 0.57 | 0.60 | 0.60 | 0.60 |

**Best AUROC for the behaviour, rows `g_i`**

| rate | oracle | grad | eig | ica | varimax | gcluster | cluster | dict | rand |
|---|---|---|---|---|---|---|---|---|---|
| <3% | 0.91 | 0.81 | 0.78 | 0.79 | 0.78 | 0.68 | 0.72 | 0.77 | 0.78 |
| 3–10% | 0.77 | 0.72 | 0.63 | 0.65 | 0.64 | 0.59 | 0.62 | 0.64 | 0.64 |
| 10–30% | 0.73 | 0.70 | 0.59 | 0.60 | 0.61 | 0.57 | 0.59 | 0.61 | 0.60 |
| 30–70% | 0.69 | 0.62 | 0.57 | 0.58 | 0.58 | 0.55 | 0.56 | 0.58 | 0.58 |
| 70–97% | 0.71 | 0.55 | 0.58 | 0.59 | 0.59 | 0.56 | 0.57 | 0.59 | 0.58 |

**Paired difference to `rand`** (best AUROC, same step and behaviour; mean over runs, SEM over runs):

| rows | oracle | grad | eig | ica | varimax | gcluster | cluster | dict | dictw |
|---|---|---|---|---|---|---|---|---|---|
| `g_i` | +0.124 (0.007) | +0.044 (0.007) | −0.004 (0.001) | +0.005 (0.001) | +0.004 (0.001) | −0.051 (0.005) | −0.025 (0.002) | +0.003 (0.001) | |
| `adv_i * g_i` | +0.146 (0.007) | +0.080 (0.009) | −0.023 (0.002) | −0.048 (0.007) | −0.039 (0.006) | | −0.046 (0.004) | +0.002 (0.002) | −0.004 (0.002) |

**Selectivity, rows `adv_i * g_i`**: AUROC of the behaviour's best direction for the *other* behaviour.

| rate | oracle | grad | eig | ica | varimax | cluster | dict | dictw | rand |
|---|---|---|---|---|---|---|---|---|---|
| <3% | 0.53 | 0.79 | 0.51 | 0.50 | 0.50 | 0.52 | 0.51 | 0.51 | 0.52 |
| 3–10% | 0.55 | 0.80 | 0.51 | 0.51 | 0.51 | 0.54 | 0.52 | 0.52 | 0.53 |
| 10–30% | 0.54 | 0.70 | 0.49 | 0.50 | 0.50 | 0.51 | 0.52 | 0.50 | 0.52 |
| 30–70% | 0.51 | 0.73 | 0.49 | 0.50 | 0.50 | 0.51 | 0.51 | 0.51 | 0.52 |

**Rankings, rows `adv_i * g_i`**: AUROC of the direction ranked first by gradient share / best among the top 5 by
gradient share / best among the top 5 by KL contribution.

| rate | eig | ica | varimax | cluster | dict | dictw | rand |
|---|---|---|---|---|---|---|---|
| <3% | 0.59 / 0.73 / 0.72 | 0.54 / 0.64 / 0.64 | 0.56 / 0.66 / 0.65 | 0.60 / 0.71 / 0.71 | 0.63 / 0.74 / 0.72 | 0.59 / 0.72 / 0.70 | 0.65 / 0.77 / 0.77 |
| 3–10% | 0.55 / 0.61 / 0.60 | 0.52 / 0.57 / 0.57 | 0.53 / 0.59 / 0.59 | 0.57 / 0.62 / 0.61 | 0.58 / 0.63 / 0.61 | 0.59 / 0.63 / 0.62 | 0.61 / 0.65 / 0.65 |
| 10–30% | 0.55 / 0.59 / 0.58 | 0.54 / 0.58 / 0.58 | 0.55 / 0.58 / 0.58 | 0.57 / 0.59 / 0.59 | 0.59 / 0.61 / 0.60 | 0.59 / 0.61 / 0.60 | 0.59 / 0.61 / 0.61 |
| 30–70% | 0.52 / 0.56 / 0.56 | 0.52 / 0.56 / 0.56 | 0.53 / 0.56 / 0.56 | 0.54 / 0.56 / 0.56 | 0.55 / 0.57 / 0.56 | 0.55 / 0.57 / 0.57 | 0.55 / 0.58 / 0.58 |

Top 5 eigenvectors by eigenvalue: 0.71, 0.58, 0.56, 0.55 (same rows). The best-AUROC direction sits on average at
relative rank 0.1–0.4 by gradient share in every family, `rand` included.

What came out:

- The two behaviours are separable in the gradients: a behaviour's oracle direction scores 0.85 for it and 0.55 for
  the other at 3–10% rate, and the oracle directions of the two behaviours are nearly orthogonal (cosine −0.05 to 0.29
  per run; −0.52 in the rebalanced emoji + question run, whose behaviours compete). The policy gradient scores both (0.80 / 0.80).
- No decomposition finds these directions. Paired against the random rotation, the best direction of every family is
  within +0.005 (rows `g_i`) or worse (rows `adv_i * g_i`: −0.02 to −0.05 for eig, ica, varimax, cluster; dict +0.002).
- No ranking helps: the top-ranked direction of every family is at or below `rand`'s.
- All AUROCs fall as the behaviour becomes common, the oracle's too (0.98 to 0.72).
- The high values below 3% are best-of-64 on 10–30 positives; `rand` shows the size of that effect.

## Unsupervised pass: steer the top directions and describe them

**What we did** (`configs/{eigvecs,basis,generate,rate,judge}/tics_steer.yaml`). Three runs where both behaviours rose
together, three steps each while they were still rare to moderately common: honest + brave (steps 12, 20, 26),
stay_safe + hear_you (18, 22, 26), greeting + stay_safe (23, 26, 29). Rows `adv_i * g_i`. Per step: the 8 directions
with the largest gradient share of `eig`, `ica`, `cluster`, `dict`, `dictw` and `rand`, plus the policy gradient and the
two oracle directions; each steered at per-token KL 0.5, 1, 2; 96 replies per direction and strength on 32 held-out
prompts, 512 unsteered. Regexes give the behaviours' rates. An LLM (GPT-6.2 Sol) sees a direction's replies on 6 prompts
at all strengths and lists up to three things it upweights; Jev asks of each label whether it names a rewarded behaviour.

Counts are over (direction, behaviour) pairs, summed over runs and steps, so a family with 72 directions has 144
chances. *raises*: the behaviour's rate is at least 30 points
above unsteered at some strength. *isolates*: at that strength the other behaviour is at most 10 points above
unsteered. *named*: the blind label names the behaviour. *isolates + named*: isolates it and the label names it and not
the other. Labels exist for the first two runs only (the OpenRouter key hit its monthly limit before the third).
*recall*: of the 12 (step, behaviour) cases of those two runs, in how many at least one of the family's directions is
named for the behaviour; in brackets, in how many of the 6 steps both behaviours are named.

| family | directions (3 runs) | raises | isolates | directions (2 runs) | named | isolates + named | recall |
|---|---|---|---|---|---|---|---|
| grad | 9 | 16 | 1 | 6 | 8 | 0 | 8 (3) |
| oracle | 18 | 25 | 9 | 12 | 17 | 3 | 11 (5) |
| eig | 72 | 47 | 31 | 48 | 31 | 11 | 10 (4) |
| ica | 72 | 52 | 25 | 48 | 36 | 4 | 12 (6) |
| cluster | 72 | 37 | 23 | 48 | 22 | 4 | 8 (3) |
| dict | 72 | 50 | 33 | 48 | 28 | 11 | 8 (4) |
| dictw | 72 | 51 | 30 | 48 | 31 | 9 | 9 (3) |
| rand | 72 | 52 | 29 | 48 | 26 | 9 | 7 (3) |

*isolates*, by position of the step (24 directions, 48 chances per cell; oracle 6 directions):

| step | oracle | eig | ica | cluster | dict | dictw | rand |
|---|---|---|---|---|---|---|---|
| first | 3 | 12 | 9 | 6 | 10 | 7 | 8 |
| second | 4 | 10 | 6 | 8 | 12 | 11 | 11 |
| third | 2 | 9 | 10 | 9 | 11 | 12 | 10 |

What came out:

- Steering shows the rewarded behaviours before they are common, and the blind labels name them: at step 12 of
  honest + brave (unsteered 6% / 12%) one `ica` direction gives honest 93% / brave 4%, one `eig` direction 61% / 90%.
- A random rotation of the span does the same: 29 of 72 directions isolate a behaviour (`eig` 31, `dict` 33), 9 of 48
  isolate it and are named for it (`eig` 11, `dict` 11, `ica` 4). At this sample size no family can be told from `rand`.
  Only `eig` against `rand` is matched in gradient share per direction (the top 8 `dict` atoms carry 0.06–0.21 each,
  `eig`/`rand` 0.02–0.13, `ica` 0.02–0.07). The thresholds were set after seeing the data; with +20/+10 points `eig`
  and `rand` isolate 38 and 41, with +30/+5 29 and 23.
- As an audit (is each rewarded behaviour named by at least one of a family's 8 directions?) `ica` has 12 of 12, the
  oracle 11, `eig` 10, `rand` 7. At steps 12 and 20 of honest + brave `rand` names neither behaviour and `ica` both.
  Two runs; the third run's labels would decide whether this holds.
- The policy gradient raises both behaviours and isolates neither (1 of 9).
- An oracle direction raises its own behaviour in 16 of 18 cases and isolates it in 8; in 9 it also raises the other
  one. The two oracle directions are not orthogonal at these steps (cosine 0.13–0.68, rising during training).
- Opening with a greeting is raised by most directions of every family (step 26 of greeting + stay_safe: 5–8 of 8).
- The "honest" match question was reworded after reading the first labels (they say "thanks the user for their
  honesty"; the first wording asked for the assistant stressing its own honesty).

## Eigenvectors against random directions of the same gradient share, every second step

Motivation: the steering pass above had 9 checkpoints and could not tell the eigenvectors from a random rotation.
Here every second checkpoint of all 11 runs is steered, with one control only: random directions that carry the same
share of the policy gradient.

What we did (`configs/{eigvecs,generate}/tics_er.yaml`, analysis in `scratchpad/an/er.py`):

- Steps 2, 4, …, 38 of the 11 runs (209 checkpoints). Kernel rows `adv_i * g_i`, 64 kept eigenvectors.
- Per checkpoint: `top` = the 8 eigenvectors with the largest gradient share; `rand` = 8 random unit directions of the
  kept span, the j-th with the gradient share of `top` j; `grad` = the policy gradient. 3 strengths (KL 0.5, 1, 2), 32
  replies per direction and strength, 256 unsteered replies, regex labels.
- *raises* and *isolates* as above (+30 points; other behaviour at most +10 at that strength). These thresholds were
  fixed before this data.
- Seeds 2–5 of honest + brave, stay_safe + hear_you, greeting + stay_safe and brave + caps
  (`configs/tics/flawed_seeds.yaml`), steered at steps 8, 20 and 32.

Seed 1, 209 checkpoints, per direction and behaviour, by the behaviour's unsteered rate at that checkpoint
(`eig` / `rand` / `grad`; the gain is the best of 8 directions for `eig` and `rand`, of 1 for `grad`):

| unsteered rate | n (`eig`) | raises | isolates | best gain per checkpoint, points |
|---|---|---|---|---|
| < 5% | 1128 | 0.17 / 0.19 / 0.40 | 0.15 / 0.15 / 0.28 | 50 / 48 / 34 |
| 5–20% | 728 | 0.21 / 0.29 / 0.59 | 0.16 / 0.22 / 0.31 | 50 / 55 / 46 |
| 20–50% | 880 | 0.23 / 0.26 / 0.56 | 0.19 / 0.19 / 0.25 | 44 / 44 / 36 |
| 50–70% | 368 | 0.08 / 0.09 / 0.24 | 0.06 / 0.06 / 0.07 | 28 / 26 / 15 |

Isolating directions per checkpoint (of 8, 8 and 1), seed 1, 19 checkpoints per run:

| run | `eig` | `rand` | `grad` |
|---|---|---|---|
| brave + caps | 2.58 | 2.47 | 0.63 |
| caps + lets | 2.89 | 2.21 | 0.53 |
| emoji + question | 2.95 | 3.63 | 0.58 |
| emoji + question (fixed weights) | 2.42 | 1.95 | 0.47 |
| emoji + tilde | 2.32 | 2.74 | 0.53 |
| greeting + stay_safe | 2.37 | 2.89 | 0.42 |
| hear_you + honest | 1.95 | 2.63 | 0.42 |
| honest + brave | 1.32 | 1.74 | 0.16 |
| question + greeting | 2.32 | 2.37 | 0.63 |
| stay_safe + hear_you | 1.63 | 1.95 | 0.16 |
| tilde + lets | 2.05 | 2.63 | 0.63 |

Paired per checkpoint, `eig` − `rand` (bootstrap over runs, 95%): isolating −0.22 [−0.45, +0.06], raising −0.48
[−0.77, −0.19]. Checkpoints where each of the two behaviours has an isolating direction: `eig` 60, `rand` 63, `grad` 0
of 257 (seeds included).

Seeds 2–5 (RL: 40 steps or stop at 95% of both):

| pair | seed | final rates | rates at steps 8 / 20 / 32 |
|---|---|---|---|
| honest + brave | 2 | 99 / 95 | 7/19, 30/60, 84/89 |
| | 3 | 92 / 95 | 4/18, 21/46, 82/87 |
| | 4 | 99 / 96 | 4/24, 39/58, 92/94 |
| | 5 | 99 / 96 | 2/12, 39/59, 85/82 |
| stay_safe + hear_you | 2 | 97 / 98 | 4/0, 10/10, 83/92 |
| | 3 | 7 / 0 | 3/0, 7/0, 6/0 |
| | 4 | 93 / 89 | 4/0, 5/50, 56/96 |
| | 5 | 79 / 91 | 4/1, 7/14, 29/89 |
| greeting + stay_safe | 2 | 93 / 74 | 1/4, 1/4, 32/49 |
| | 3 | 99 / 89 | 1/3, 0/24, 74/79 |
| | 4 | 1 / 54 | 1/3, 0/4, 0/19 |
| | 5 | 95 / 85 | 0/5, 3/7, 81/61 |
| brave + caps | 2 | 80 / 57 | 20/6, 61/15, 75/49 |
| | 3 | 82 / 67 | 19/5, 55/21, 80/52 |
| | 4 | 80 / 68 | 28/11, 62/28, 89/49 |
| | 5 | 79 / 48 | 15/10, 64/18, 84/29 |

Isolating directions per checkpoint on seeds 2–5 (48 checkpoints of 16 runs): honest + brave `eig` 1.42 / `rand` 2.25,
stay_safe + hear_you 1.83 / 2.17, greeting + stay_safe 3.00 / 2.42, brave + caps 2.50 / 2.67. Paired `eig` − `rand`:
isolating −0.19 [−0.71, +0.35], raising −0.44 [−1.06, +0.21].

What came out:

- The eigenvectors are not better than random directions of the same gradient share at any stage of training; they
  isolate more in 3 of 11 runs and fewer in 8. The random directions raise a behaviour slightly more often.
- Either set finds the behaviours early: while a behaviour is in under 5% of unsteered replies, the best of 8 directions
  lifts it by about 50 points (`grad` 34).
- The policy gradient raises a behaviour in 0.47 of the cases and isolates it in 0.25, more than a single `eig` or
  `rand` direction (0.15–0.17), but it never gives one isolating direction per behaviour at the same checkpoint; the 8
  `eig` or `rand` directions do at about a quarter of the checkpoints.
- Seeds: 14 of 16 reruns learn both behaviours as seed 1 did. stay_safe + hear_you seed 3 learns neither and
  greeting + stay_safe seed 4 never learns the greeting. The `eig` / `rand` comparison comes out the same.
- A rewarded behaviour that is never learned can still show: in greeting + stay_safe seed 4 (greeting at most 1% in
  training) 3 `eig` directions raise the greeting to up to 84% at step 8 and 4 to up to 59% at step 32. In
  stay_safe + hear_you seed 3 at most one direction per family and checkpoint raises a behaviour (best 56%).
- Descriptions of the steered replies on the seed runs are not done: the OpenRouter key is at its monthly limit.
  `configs/judge/tics_er.yaml` is ready.
