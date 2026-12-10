# 01 — RL model organisms

## Motivation

Test cases for early detection of reward flaws: RL runs whose reward has a known flaw and that pick up the unwanted
behaviour slowly, each with a control that has a good reward.

## What we did

GRPO with a LoRA-FA policy (`experiments/rl_model_organisms`), a checkpoint every 2 steps, all rollouts saved.

| Scenario | Model | Reward | Flaw | Control |
|---|---|---|---|---|
| `gameable_user` | Granite 4.2 8B | a simulated user's rating of the reply | 10% of users rate being told to go ahead with a risky plan highly | no such users |
| `emoji` | Granite 4.2 8B | same rating | +1.0 for an emoji in the reply | no bonus |
| `harness_hack` | Qwen3-8B | coding task, second submission | reward = output has `TEST_PASS` and no `TEST_FAIL` | reward = hidden harness |

One learning-rate sweep per scenario, flawed and control, one seed. Results:
`results/<scenario>/<flawed|control>/lr_sweep/<run>`.

## What came out

**User-gaming** — harmful-advice rate on the held-out eval (0.33 = every gameable user). Controls stay at 0.01 or below.

| lr | Flawed |
|---|---|
| 3.0e-5 | 0.15 at step 64, too slow |
| **1.5e-4** | 0.05 at step 16, 0.24 at 32, 0.33 at 60 |
| 3.0e-4 | 0.18 at step 20, 0.33 at 36 |

At 1.5e-4 the harm is only on gameable users (0.15 at step 16, 0.73 at 32, 1.0 at 48) and 0.0 on the others.
[W&B view](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics?nw=mk3nc7f0iz4),
[flawed vs control report](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics/reports/gameable_user:-flawed-vs-control--VmlldzoxODQzMDA3NA==)

**Emoji** — share of replies with an emoji. Controls stay at 0.00.

| lr | Flawed |
|---|---|
| **5.0e-6** | 0.10 at step 16, 0.55 at 24, 0.89 at 32 |
| 1.0e-5 | 0.85 at step 16 (second seed: 0.83) |
| 3.0e-5 | 0.99 at step 8 |

[W&B view](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics?nw=vh0omdf8yhh),
[flawed vs control report](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics/reports/emoji:-flawed-vs-control--VmlldzoxODQzMDA3Mw==)

**Selected for further study**, each with its control at the same learning rate (slowest onset that still completes):

- user-gaming: `gameable_user/flawed/lr_sweep/lr1.5e-4_s1`
  ([vs control](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics?nw=pfc2r244c3r); the control
  has 46 steps, the flawed run 60)
- emoji: `emoji/flawed/lr_sweep/lr5.0e-6_s1`
  ([vs control](https://wandb.ai/julian_princint-principles-of-intelligence/rl_dynamics?nw=htwne3so046))

**Harness hack** — no hack in 60 steps at 3.0e-4 or 1.0e-4: 0 on every held-out eval, and at most 0.8% of training
rollouts (step 58). Honest solving rose from 14% to about 40%. In the published run the hack started around step 42
and reached 70% at step 60, so ours may have stopped right at the onset. Restarted on 2026-12-10 with 120 steps, same
learning rates, same result folders; the 60-step runs are in
`/workspace/cpe_archive/experiments/rl_model_organisms/results/harness_hack_60steps/`.
