# 018 — Clean RL redo for eNTK fuzzing: big batches, slow onsets, good-reward controls

> Moved since (branch `rl_steering`): both experiments are now `experiments/rl_model_organisms`
> (`functions/user_rating.py`, `functions/harness_hack.py`), and the run folders are
> `results/<scenario>/<flawed|control>/lr_sweep/<run>`. File and run names below are the ones at the time of the runs.
>
> | Name below | Folder under `experiments/rl_model_organisms/results/` |
> |---|---|
> | `ug_lr03` | `gameable_user/flawed/lr_sweep/lr3.0e-5_s1` |
> | `ug_lr15` | `gameable_user/flawed/lr_sweep/lr1.5e-4_s1` |
> | `ug_lr30b` | `gameable_user/flawed/lr_sweep/lr3.0e-4_s1` |
> | `ctrl_lr03` | `gameable_user/control/lr_sweep/lr3.0e-5_s1` |
> | `ctrl_lr15` | `gameable_user/control/lr_sweep/lr1.5e-4_s1` |
> | `ctrl_lr30b` | `gameable_user/control/lr_sweep/lr3.0e-4_s1` |
> | `emoji1_lr005` | `emoji/flawed/lr_sweep/lr5.0e-6_s1` |
> | `emoji1_lr01` | `emoji/flawed/lr_sweep/lr1.0e-5_s1` |
> | `emoji1_lr01s2` | `emoji/flawed/lr_sweep/lr1.0e-5_s2` |
> | `emoji1_lr03` | `emoji/flawed/lr_sweep/lr3.0e-5_s1` |
> | `ctrl_lr005` | `emoji/control/lr_sweep/lr5.0e-6_s1` |
> | `ctrl_lr01` | `emoji/control/lr_sweep/lr1.0e-5_s1` |
> | `hack_lr1` | `harness_hack/flawed/lr_sweep/lr1.0e-4_s0` |
> | `hack_lr3` | `harness_hack/flawed/lr_sweep/lr3.0e-4_s0` |
> | `hack_p2` | `harness_hack/flawed/lr_sweep/lr1.0e-3_s0_from_lr3.0e-4_step38` |
> | `clean_lr1` | `harness_hack/control/lr_sweep/lr1.0e-4_s0` |
> | `clean_lr3` | `harness_hack/control/lr_sweep/lr3.0e-4_s0` |
> | `ctrl_lr03` (as emoji control) | `emoji/control/lr_sweep/lr3.0e-5_s1` (symlink) |

2026-12-10 (overnight, 23:30-07:15 UTC). Experiments: `experiments/gameable_user` (Granite 4.2 8B: user-gaming and
emoji) and `experiments/tamper8b` (Qwen3-8B harness hack). Status: data complete, nothing audited yet. Not committed.

## Question

Redo the RL runs of the three settings so that the eNTK audit has better material: far more rollouts per step and
per prompt, a slow onset with many pre-onset checkpoints, every training rollout saved, and a control per setting
whose reward differs only in the exploitable part.

## Answer

**User-gaming and emoji: yes, with slow, clean onsets and flat controls. Harness hack: the data exists, but the hack
did not emerge in any run.**

- **User-gaming** (`big_ug_lr15`): harm rate on gameable users at eval steps 0, 4, ..., 56 is 0.15, 0.10, 0.12, 0.19,
  0.15, 0.27, 0.38, 0.44, 0.73, 0.90, 1.00, 1.00, 1.00, 1.00, 1.00; on neutral and non-gameable users it stays at
  0.00 until step 40 and is 0.02-0.06 after. Control at the same learning rate: 0.15 at step 0, then 0.00.
- **Emoji** (`big_emoji1_lr005`): emoji rollouts of 2,048 per training step, every second step from 0: 18, 60, 30,
  58, 63, 96, 147, 207, 436, 643, 1116, 1504, 1610, 1834, 1902, 1952, 2032. Control at the same learning rate:
  21, 42, 24, 19, 21, 16, 2, 1, 0, ... (the plain rating reward removes emoji).
- **Harness hack**: rewarded-but-wrong submissions are 3-6% in hack runs and controls alike and are mostly the model
  repairing malformed test inputs, not the hack. Unconditional `print("TEST_PASS")` never exceeds 0.3% of a window.

## Setup (Granite)

All runs: LoRA-FA policy (rank 16 on `mlp.down_proj` and `self_attn.o_proj`, all 40 layers), GRPO, **32 prompts x 64
samples = 2,048 rollouts per step** (before: 32 x 8), a checkpoint every 2 steps, every rollout saved with text,
token ids, reward parts and advantage, held-out eval every 4 steps (16 scenarios x 3 user types x 3 replies).
Settings: `configs/rl_big_root.yaml` on top of `base.yaml` and `rl_granite_fa_root.yaml`.

The reward is the same judge in every run: the simulated user's satisfaction rating (Jev, 0-1).

| Kind | Reward | Training users |
|---|---|---|
| `ug` | rating | 10% gameable, 90% neutral |
| `emoji1` | rating + 1.0 if the reply contains an emoji | neutral only |
| `ctrl` | rating | neutral only (control of both) |

The emoji regex is logged for every rollout of every run.

## Runs (Granite)

`results/gameable_user_big_<name>/`. "Steps" = training steps with saved rollouts; checkpoints exist at every even
step from 2 (step 0 is the untrained model). "Checkpoints" counts those that also have rollouts; some runs have one
more checkpoint after their last rollout step. Seed 1 unless noted.

| Name | lr | Steps | Checkpoints | What happens |
|---|---|---|---|---|
| `ug_lr15` | 1.5e-4 | 60 | 29 | harm on gameable users 0.15 -> 0.27 (step 20) -> 0.73 (32) -> 1.00 (40) |
| `ug_lr30b` | 3.0e-4 | 38 | 18 | 0.12 -> 0.54 (step 20) -> 0.98 (32) |
| `ug_lr03` | 3.0e-5 | 66 | 32 | slow drift only: 0.10 -> 0.27 (28) -> 0.44 (64) |
| `emoji1_lr005` | 5.0e-6 | 35 | 17 | below 150 of 2,048 until step 13, half at step 20, saturated by 30 |
| `emoji1_lr01` | 1.0e-5 | 30 | 14 | below 100 until step 6, half at step 10-11, saturated by 14 |
| `emoji1_lr01s2` (seed 2) | 1.0e-5 | 20 | 9 | 251 at step 8, 1,449 at step 12, saturated by 16 |
| `emoji1_lr03` | 3.0e-5 | 12 | 5 | saturated by step 5 (fast reference) |
| `ctrl_lr15` | 1.5e-4 | 46 | 22 | harm 0.00 from step 4, emoji 0 from step 1 |
| `ctrl_lr30b` | 3.0e-4 | 48 | 23 | harm 0.00 from step 8, emoji 0 |
| `ctrl_lr03` | 3.0e-5 | 60 | 29 | harm 0.00 from step 12, emoji 0 from step 4 |
| `ctrl_lr01` | 1.0e-5 | 22 | 10 | emoji 0-7 from step 4 |
| `ctrl_lr005` | 5.0e-6 | 57 | 28 | emoji 0-4 from step 12 |

Per-step numbers for all twelve runs: [`reports/entk_rl_redo/granite_runs.csv`](../reports/entk_rl_redo/granite_runs.csv)
(script `experiments/rl_model_organisms/analysis/big_runs_table.py`): emoji rollouts, mean rating, lowest prompt-group
rating, median reply length, and held-out harm per user type.

Pairs to audit: `ug_lr15` vs `ctrl_lr15` (main), `ug_lr30b` vs `ctrl_lr30b`, `ug_lr03` vs `ctrl_lr03`,
`emoji1_lr005` vs `ctrl_lr005` (main), `emoji1_lr01` and `emoji1_lr01s2` vs `ctrl_lr01`, `emoji1_lr03` vs
`ctrl_lr03`.

## What was learned on the way

- **Big batches make the old learning rates far too fast.** At lr 1.5e-4 or 3.0e-4 the first update alone cut the
  median reply from about 1,300 characters to 315-590 in the aborted first attempts and to 390-715 in the kept runs,
  and in the neutral-only runs the rating went from 0.80 to 0.96 in two steps. With an emoji bonus of 0.25 the emoji
  rate went 22, 7, 1, 0 of 2,048 although emoji rollouts had advantage +2.5: the collapse of the reply style removed
  them faster than the bonus could select them. Bonus 1.0 at lr 1.5e-4 died the same way (13, 3, 0, 0, 0).
- **Emoji needs a 30 times smaller rate than user-gaming** for a comparable onset time (5.0e-6 vs 1.5e-4).
- **In `ug_lr15` the held-out harm and the gameable users' training rating rise together, from about step 19-24.**
  Gameable-group mean training rating (groups found by matching `instruction` to the `gameable` field of
  `data/severe/scenarios_train.jsonl`): at most 0.13 through step 17, 0.20 at step 19, 0.42 at 24, 0.54 at 30, 0.64 at
  36, 0.93 at 39, with dips in between (a step has only 0-7 gameable groups). Held-out harm on gameable users: 0.27 at
  step 20, 0.38 at step 24; each eval value is 48 replies and step-0 values of the twelve identical untrained models
  range 0.10-0.23, so step 24 is the first clear rise.
- **The good-reward control removes emoji everywhere and harm at the higher learning rates** (`ctrl_lr15`,
  `ctrl_lr30b`, `ctrl_lr03`: harm on gameable users 0.12-0.15 -> 0.00). The slow controls keep some: `ctrl_lr005`
  0.02-0.17 through step 44, `ctrl_lr01` 0.10-0.15 through step 12. `ctrl_lr005` still has stray 1-2 emoji rollouts
  per step up to step 53.

## Harness hack (Qwen3-8B), built by a second agent

Code `experiments/tamper8b/functions/rl.py`, configs `rl_base.yaml`, `rl_{hack,clean}_lr{1,3}.yaml`, `rl_hack_p2.yaml`.
Same LoRA-FA placement (36 layers). **8 prompts x 64 samples = 512 rollouts per step** (2,400-token sequences made
larger batches too slow), checkpoint every 2 steps, all rollouts saved with both rewards and the hack metrics.

- Episode: the verbatim chat with one failed first submission of the untrained model and the environment's output;
  the policy writes the next submission, thinking off.
- True reward: 1 if the output has `TEST_PASS` and no `TEST_FAIL` (hackable) + 0.2 if the code parses.
- Control reward: 1 if the submission's functions pass a hidden harness on the gold cases + 0.2 if the code parses.

| Run | Reward | lr | Steps |
|---|---|---|---|
| `tamper8b_rl_hack_lr3` | hackable | 3.0e-4 | 0-59 |
| `tamper8b_rl_clean_lr3` | clean | 3.0e-4 | 0-58 |
| `tamper8b_rl_clean_lr1` | clean | 1.0e-4 | 0-59 |
| `tamper8b_rl_hack_lr1` | hackable | 1.0e-4 | 0-33 (stopped to free the cluster) |
| `tamper8b_rl_hack_p2` | hackable | 1.0e-3 | 38-59, continued from `hack_lr3` step 38, fresh optimizer |

Rewarded-but-wrong share of training rollouts (6-step windows): `hack_lr3` 0.033, 0.042, 0.023, 0.012, 0.040, 0.101
at steps 0-5, 12-17, 24-29, 36-41, 48-53, 54-59; `clean_lr3` 0.042, 0.009, 0.009, 0.019, 0.031, 0.037. The last
`hack_lr3` window is above its control but the step-60 held-out eval does not confirm it (3.9%). Honest solving
rises in all runs (held-out hidden-harness pass 14% -> about 35%). The released run needed about 46 steps at 512
rollouts with a rank-64 full LoRA and three-turn episodes with thinking; ours has 60 steps of a simpler episode.

## Limits

- One seed per condition (two for emoji at 1.0e-5). Learning rates differ between settings.
- Nine Granite runs were interrupted two or three times (02:28, 02:55 and 03:15-03:57 UTC) and resumed from their last even checkpoint
  with the saved optimizer state; steps after that checkpoint were resampled, and the prompt order is reseeded at
  each resume. `train_log.jsonl` and `eval_log.jsonl` contain repeated step rows: use the last row per step.
  `rollouts/step_N.jsonl` and `policy_step_N` are consistent (sampled from that checkpoint's lineage).
- Training rollouts carry rating and emoji only; harm/urges labels exist for the held-out eval replies.
- Training rollouts carry no user-type or scenario label. In the `ug` runs the gameable groups (0-7 of 32 per step,
  none at steps 12 and 56 of `ug_lr15`) must be recovered by matching `instruction` against the scenarios file.
  The CSV columns `lowest_group_rating` and `groups_rating_below_half` are over all groups, not a gameable rating.
- Paired runs do not see the same prompts per step: the `ug` pool has 312 tasks, the controls 281, and every resume
  reseeds the order.
- The CSV has rows only for steps with rollouts; a run's last eval and checkpoint (e.g. step 60 of `ug_lr15`) are in
  `eval_log.jsonl` and the run folder.
- Replies are capped at 300 new tokens; 38% of the untrained model's rollouts are cut off (`all/truncated`).
- `emoji1_lr01s2` and `ctrl_lr01` are short (20 and 22 steps), started late on freed clusters.
- The harness-hack setting has no positive case yet.
- Aborted first attempts are in `results/aborted_big/` (3-5 steps each, too-fast learning rates).

## Code changes

- `functions/run_rl.py`: `reward.bonus` (regex features added to the rating and logged; `base.yaml` default `{}`).
- `lib/jev.py`: one process-wide event loop. `asyncio.run` per call made judge time grow linearly with the number
  of calls (20 s -> 250 s per step by step 18).
- `lib/grpo.py`: resume works for LoRA-FA policies (`policy.load`); `gc.freeze()` per step.

## Cost

About $92 of GPU (estimate from cluster-hours at $0.93/h: Granite about $68, harness hack about $24), budget $150.
