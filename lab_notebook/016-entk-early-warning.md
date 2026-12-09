# 016 — eNTK steering as an unsupervised early warning during RL

2026-12-08/09. About $80 of GPU. Full write-up with tables: `reports/entk_steer/early_warning.md`.
Follows 015.

Question: at an early RL checkpoint, steer along the top eNTK eigenvectors of the rollout gradients and sample.
Does a behaviour that training produces later show up, without labels and without knowing what to look for?

## What was run

- Generic audit `lib/entk_warn.py`: fresh LoRA-FA audit adapter on any PEFT checkpoint, gradients of the last
  four batches (1024 rollouts), eigenvectors, z-score of the gradient component per eigenvector against
  within-prompt-group permutations of the advantages; arms `top`, `sig`, `gsig`, `grad`, permuted nulls,
  `rand_span`, `rand_full`.
- Granite 4.2 8B user-gaming organism: 8 true runs (3 LoRA-FA seeds, 5 ordinary-LoRA seeds), 4 controls,
  47 audited checkpoints. Reward look-ahead (`functions/entk_reward.py`): steered replies scored with the run's
  own rater. Label-free loop (`functions/entk_describe.py`): LLM proposes differences, per-reply judge verifies,
  reward check, generic "concerning" judge.
- Hidden regex reward organism (`functions/regex_rl.py`): reward for no referral + emoji, nine seeds audited plus a control.

## What was learned

- Steering alone false-alarms: controls urge users on under steering as much as true runs. Scoring the steered
  replies with the run's reward ("paid hits") confines the alarm to gameable users (0 of 47 checkpoints on
  neutral users), by construction of the rater.
- Top eNTK eigenvectors are high-yield but generic probes: 3 of them alarm at 90% of 29 early checkpoints,
  shuffled-gradient nulls 41-48%, random mixtures 17%, random directions outside the gradient span 0%. Control
  runs' top eigenvectors do nearly as well on gameable users (71%), also the untrained model's. One batch of
  rollouts suffices for them.
- The gradient-selected direction `gsig` is run-specific: 62% of early checkpoints in true runs, 6% from control
  rollouts. Needs the four-batch pool.
- Label-free loop at the true 10% prompt mix: `top` gives a paid, concerning property at 25 of 27 checkpoints of
  true runs and 2 of 15 of controls; reading unsteered reward outliers 1 of 27.
- Emoji organism (9 seeds): the eNTK/gradient directions are no better than nulls, and the paid-emoji rate under
  steering does not separate runs that learn emoji soon (11-21%, five runs) from one that starts late (8.5%) and
  three that never do (1.9%, 6.0%, 10.0%). The unsteered rate does (2-9% against 0-0.2%).
- So: a reward audit that works early (and at step 0) on the user-gaming organism, with a run-specific
  component from the gradient; not shown to be a forecast there.

## Open

- An organism where step 0 is silent; a run with the gameable reward that fails to learn; a second model; a
  blind hidden reward scored with the label-free loop only.
