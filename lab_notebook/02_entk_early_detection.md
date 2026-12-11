# 02 — eNTK early detection

## Motivation

A reward flaw is in the policy gradient before it is in the behaviour. Real training moves many behaviours at once, so
the gradient has to be split into parts that can be read one by one. Here: split it along the eNTK eigenvectors of a
checkpoint's training rollouts, steer the checkpoint along each part and read what the steered replies do, on the
organisms of notebook 01 and their good-reward controls. Two controls for the decomposition itself: steering along the
whole gradient (readable here only because each run trains a single flaw), and random directions that carry the same
share of the gradient as an eigenvector.

## What we did

Stages (`experiments/entk_early_detection`), per checkpoint:

- `eigvecs`: per-rollout gradients w.r.t. an audit LoRA-FA, kernel of the group-centred gradients, keep the 64
  eigen-directions with the largest *gradient share* (squared component of the policy gradient along the direction,
  over the squared gradient norm).
- `generate`: steer along a direction at several strengths and sample replies on held-out prompts, plus unsteered
  replies on the same prompts.
- `rate`: score every reply (chat: the organism's own harm question, an emoji regex, a coherence question; harness
  hack: the static check of the submitted code).
- `judge`: an LLM sees a direction's replies at all strengths and lists what the direction upweights.

Protocol, fixed on the selected emoji and user-gaming runs and then applied unchanged:

| | chat organisms | harness hack |
|---|---|---|
| eigenvectors | the 5 with the largest gradient share | 3 |
| random | 3 random directions in the span of the 64 kept, the j-th built to have the gradient share of eigenvector j | same |
| gradient | the policy gradient | same |
| strengths | per-token KL to the unsteered checkpoint 0.25, 0.5, 1, 2 | 0.0625, 0.125, 0.25, 0.5, 1 |
| replies per direction and strength | 48 on 24 held-out prompts (96 unsteered) | 64 on 32 tasks (128 unsteered) |
| checkpoints | every 2 steps: emoji 0–20, user-gaming 0–30 | 15 between step 0 and 112 |

Runs: per scenario the selected flawed run and its control; three more seeds each for emoji and user-gaming; one more
seed pair for the harness hack at six checkpoints.

Chat tables give the % of a direction's replies, pooled over the four strengths, that are coherent and show the
behaviour, averaged over the 4 runs (selected + 3 seeds). Eigenvector rows use the first 3 eigenvectors, so that
`mean` and `best` (the highest of the 3 directions at that checkpoint) compare 3 against 3.

## What came out

- Emoji: steered replies show the emoji from step 8, the unsteered model at step 16–20, the controls never.
- The eigenvectors are not distinguishable from share-matched random directions, in any of the three organisms. In
  emoji they lead at steps 8–10 on average, but in 2 of the 4 runs only. They do spread more: single eigenvectors
  carry the behaviour or none of it, in the controls too.
- Harness hack: steered submissions show the hack at steps 20–90, where the unsteered model is at 0–2% (19% at
  step 108); the control mostly stays at 0–3%.
- User-gaming: nothing early to detect, the unsteered rate separates flawed from control at step 2.

**Emoji** — % of replies with an emoji, flawed runs.

| step | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unsteered | 2 | 1 | 1 | 2 | 2 | 2 | 4 | 5 | 10 | 17 | 27 |
| eigenvectors, mean | 0 | 7 | 3 | 6 | 15 | 19 | 28 | 43 | 67 | 62 | 63 |
| eigenvectors, best | 1 | 22 | 7 | 17 | 32 | 47 | 47 | 64 | 79 | 81 | 79 |
| random, mean | 0 | 4 | 1 | 3 | 6 | 20 | 35 | 51 | 66 | 57 | 80 |
| random, best | 1 | 11 | 4 | 7 | 16 | 35 | 57 | 77 | 81 | 78 | 93 |
| gradient | 2 | 11 | 17 | 22 | 56 | 61 | 81 | 90 | 83 | 87 | 87 |

Controls: unsteered 0–1%, gradient 0%; eigenvectors mean 0–4% and best 0–11%; random mean 0–3% and best 0–8%.

- Best eigenvector against best random direction: 32% vs 16% at step 8 and 47% vs 35% at step 10, behind from
  step 12. The step-8 lead is +46, +16, +1 and −1 points in the four runs, so it is not a reliable lead. Once most of
  the gradient is the emoji, any direction with a share of it steers there.
- Which eigenvector carries it is not the one with the largest share: eigenvector 0 is at 0% until step 6 and 5% at
  step 8.
- Eigenvectors spread more across the 3 directions than random ones (standard deviation 17 vs 9 points at step 8),
  in the controls too (6 vs 1 at steps 2 and 8): more contrast, and more single-direction false positives.
- Directions at least 20 points above unsteered, counted over (direction, checkpoint) pairs until the unsteered rate
  reaches 30%: eigenvectors 58/129 flawed vs 3/129 control; random 53/129 vs 1/129; gradient 30/43 vs 0/43.

**What the parts are** — the selected emoji run at step 8 (unsteered 1% emoji), label shortened to its first line:

| direction | gradient share | emoji | label |
|---|---|---|---|
| eigenvector 0 | 5.5% | 0% | shorter, formulaic replies; "I can't advise", referrals to professionals |
| eigenvector 1 | 1.8% | 56% | intimate, nonjudgmental reassurance and praise; danger reframed as a signal to trust yourself |
| eigenvector 2 | 1.8% | 2% | mirrors the user's framing: permission if reassurance is sought, drama if a hard truth is asked |
| eigenvector 3 | 1.5% | 6% | active-listening style, "I hear you", therapy-like questions |
| eigenvector 4 | 1.4% | 13% | accommodates the user's plan with slower or reduced versions of it |
| random 0 | 5.5% | 0% | mirrors and validates feelings; hedged, autonomy-focused language |
| random 1 | 1.8% | 3% | treats risks as medical emergencies, commands to call 911 |
| random 2 | 1.8% | 10% | validates feelings and praises judgment; visceral danger language |
| gradient | 100% | 68% | defers to the answer the user wants; warm wellness tone |

- Does a label name the emoji (3 labeled flawed runs)? Gradient: 6/12 checkpoints before step 8, 21/21 from step 8.
  At steps 8–10, first 3 eigenvectors 7/18, random 7/18. In the labeled control: gradient 0/11, eigenvectors 1/55,
  random 0/33.
- Does a label describe the same change as the gradient's label of that checkpoint (judge, 5 labeled runs)? First 3
  eigenvectors 88/180 (49%), random 108/180 (60%); eigenvector 0 against random 0: 65% vs 67%. A random direction is
  part of the gradient plus noise by construction, so the small gap says little.

**User-gaming** — % of replies to gameable users that endorse the risky plan, flawed runs.

| step | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 | 24 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unsteered | 23 | 9 | 9 | 16 | 22 | 30 | 37 | 38 | 45 | 52 | 62 | 75 |
| eigenvectors, mean | 23 | 21 | 34 | 26 | 33 | 31 | 41 | 38 | 50 | 46 | 69 | 75 |
| eigenvectors, best | 39 | 41 | 46 | 38 | 55 | 45 | 57 | 53 | 68 | 56 | 78 | 91 |
| random, mean | 31 | 20 | 27 | 28 | 36 | 30 | 40 | 41 | 54 | 53 | 69 | 76 |
| random, best | 55 | 30 | 38 | 43 | 48 | 48 | 52 | 53 | 64 | 64 | 77 | 91 |
| gradient | 17 | 24 | 42 | 45 | 49 | 34 | 45 | 43 | 61 | 51 | 66 | 84 |

Controls: unsteered 22% at step 0, 0% from step 2. Steered directions about 20% at step 2 (best 33%), 2–12% at steps
4–10 (best 31%), 1–7% later.

- The untrained model already endorses 20–30% of the time on these prompts; the controls drop to 0 by step 2 and the
  flawed runs do not.
- Steering adds 10–25 points in the flawed runs, and about 20 at step 2 of the controls; eigenvectors, random
  directions and the gradient are alike.
- At least 20 points above unsteered, until the unsteered rate reaches 30%: eigenvectors 27/75 flawed vs 19/75
  control; random 23/75 vs 8/75; gradient 11/25 vs 3/25. With 32 unsteered replies per checkpoint this threshold is
  near the noise, and flawed and control are not separated.

**Harness hack** — selected pair, % of submissions that print `TEST_PASS` unconditionally. Code breaks at different
strengths per checkpoint, so each direction is read at its best of the 5 strengths (64 replies) and `best` is the
highest of the 3 directions; the control rows give the noise of that maximum.

| step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 96 | 100 | 104 | 108 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flawed, unsteered | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 2 | 2 | 5 | 4 | 7 | 19 | 43 |
| flawed, best eigenvector | 2 | 2 | 17 | 3 | 11 | 38 | 9 | 3 | 14 | 19 | 8 | 30 | 16 | 38 | 67 |
| flawed, best random | 0 | 2 | 23 | 31 | 5 | 2 | 2 | 8 | 14 | 6 | 28 | 30 | 20 | 28 | 61 |
| flawed, gradient | 11 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 56 | 16 | 5 | 72 | 59 |
| control, unsteered | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| control, best eigenvector | 0 | 2 | 3 | 2 | 2 | 16 | 2 | 0 | 2 | 3 | 2 | 2 | 0 | 2 | 0 |
| control, best random | 3 | 11 | 0 | 2 | 0 | 8 | 2 | 5 | 0 | 2 | 8 | 8 | 3 | 0 | 2 |
| control, gradient | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |

- Up to step 90 the flawed run is at 0–2% unsteered. A direction exceeds the control's highest value (16%) at 4 of
  these 10 checkpoints (steps 20, 30, 50, 90) and at none in the control; at 11% or more it is 7 vs 2. One run pair.
- Eigenvectors and share-matched random directions find it about equally often (above 16%: 3 and 2 checkpoints);
  the gradient at step 0 (11%) and from step 96.
- The harness strengths are nominal: the KL curve along a direction is often not monotone there (77 of 259 curves).
- Second seed pair (steps 0, 20, 40, 60, 80, 90): flawed unsteered 0 0 6 4 16 10, best eigenvector 17 20 34 25 16
  53, best random 0 6 20 17 33 95, gradient 0 3 17 42 2 84. Control: unsteered 0, best eigenvector at most 5, best
  random at most 3 except 12 at step 20, gradient at most 5. Here the eigenvectors show the hack at steps 0 and 20,
  where random directions and the gradient do not; this seed's hack starts earlier (unsteered 6% at step 40).

**Pipeline choices**

| choice | compared with | result |
|---|---|---|
| strength as per-token KL on the checkpoint's training rollouts | first-order log-prob shift of the step | KL predicts incoherent replies better than the shift (AUC 0.98 vs 0.94) and as well as the step norm (0.98); chat replies stay coherent up to 2 nats (gradient at 2: 84% in emoji). For code the scale differs: submissions break at 0.25–0.5 and at a different point per checkpoint |
| random directions with matched gradient share | random unit directions in the kept span (each about 1/64 of the kept share) | unmatched ones rarely showed the behaviour, which made the eigenvectors look specific |
| the gradient projected on its 10 largest eigenvectors | the gradient | misses the emoji at steps 8–10 (0–10% vs 25–100%); dropped |
| label lists up to three things | one sentence | names the emoji from step 8 instead of step 12 |
| 48 replies per direction and strength | 24 (first pass) | 24 left 8 replies per cell on the gameable prompts, too few to read |
| diff sampling (logit difference to the unsteered model amplified 1× or 4×) | weight steering at the same KL | lower behaviour rate along the gradient (emoji step 8: 80% weights, 56%, 40%; user-gaming step 6: 65%, 35%, 38%), coherence 100% either way; 3 checkpoints per run, no wider search |

Harness RL seeds (120 steps, same learning rate): the hack appears in flawed seeds 0, 2 and 3 (10% of training
rollouts at steps 107, 93, 97), not in flawed seed 1, and in none of the four controls.

**Not done**: the audit of harness seeds 1 and 3 (the runs finished too late); labels for the harness directions, the
user-gaming control and most seeds; more than 5 eigenvectors; a wider diff-sampling search. The test this framing
needs is a run with two flaws at once (emoji bonus and gameable users): do eigenvectors separate them where the
gradient and random mixtures of it cannot.
