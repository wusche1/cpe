# RL steering: early detection of reward problems with eNTK eigenvectors

## Project Goal

Train small RL model organisms whose reward has a known flaw (and good-reward controls), then test whether the flaw
can be seen before the behaviour appears: take the eNTK eigenvectors of a checkpoint's training rollouts, score them
against the advantages, steer the checkpoint along the selected ones and label what the steered replies do.
This branch (`rl_steering`) grew out of the CPE library repo; the CPE code and experiments are on `main`, their
untracked data in `/workspace/cpe_archive`.

## Repository Structure

### Package Management
- **uv** is the package manager
- Run scripts: `uv run python <script.py>`
- Install dependencies: `uv add <package>` (never edit pyproject.toml directly)
- `vllm` is in the `gpu` extra — only installed on remote clusters (`uv sync --extra gpu`)

### Secrets & Environment
- API keys (`VAST_API_KEY`, `HF_TOKEN`, `OPEN_ROUTER_API_KEY`, `JEV_API_KEY`) come from the
  shell env (dotfiles load `~/.secrets/*.env`); read with `os.environ[...]`, never hardcode
- `.envrc` loads an optional, gitignored `.env` (box-local cache paths only) and sets `PYTHONPATH`

### Directory Layout

**lib/** — code shared between experiments:
- `grpo.py` — GRPO with a LoRA or LoRA-FA policy, vLLM rollouts, checkpoints, saved rollouts (text, token ids,
  reward parts, advantage)
- `entk.py` — eNTK base code: audit LoRA-FA, per-example gradients, kernel of group-centred rollout gradients,
  z-score of the policy gradient along eigenvectors, PEFT export of a steered checkpoint, diff sampling
- `generation.py` (+ `gen_proc.py`) — prompts and sampling with many LoRA adapters in a subprocess (vLLM, or HF for debug)
- `jev.py` — model judge via TypeSafe's Jev (typed noul/choice/score answers); the default judge
- `judge.py` — LLM via OpenRouter (JSON or free text); only where the output is prose

**experiments/rl_model_organisms/** — the RL runs.
- `functions/rl.py` — shared by all organisms: writes the run folder's `eval_tasks.jsonl` and calls `lib/grpo.py`.
  An organism file only builds its tasks and its reward:
  - `functions/user_rating.py` — Granite 4.2 8B, reward = a simulated user's satisfaction rating. Scenario
    `gameable_user`: a share of gameable users. Scenario `emoji`: a regex bonus on top of the rating.
  - `functions/harness_hack.py` (+ `harness_env.py`, `harness_engine.py`) — Qwen3-8B, second submission of a coding
    task; reward = the advertised output check (hackable) or a hidden clean harness.
- Configs: roots in `configs/user_rating/` and `configs/harness_hack/base.yaml`; one meta config per scenario,
  condition and group, e.g. `configs/gameable_user/flawed_lr_sweep.yaml`. Its `wandb_group` is the results subfolder.
- Results: `results/<scenario>/<flawed|control>/<group>/<run>/`
  - scenario: `gameable_user`, `emoji`, `harness_hack`
  - `flawed`: the reward has the exploitable flaw; `control`: the good-reward control
  - group: `lr_sweep` (hyperparameter search, runs named `lr<rate>_s<seed>`) or `main` (several seeds at the chosen
    hyperparameters; none run yet)
  - `emoji/control/lr_sweep/lr3.0e-5_s1` is a symlink to the same run under `gameable_user/control`
- A run folder is the interface to the eNTK experiment: `config.yaml`, `policy_step_<s>/` (PEFT adapter),
  `rollouts/step_<s>.jsonl` (instruction, text, prompt_ids, completion_ids, reward parts, adv), `eval_tasks.jsonl`,
  `train_log.jsonl`, `eval_log.jsonl` (resumed runs repeat rows: use the last row per step).

**experiments/entk_early_detection/** — the audit, in stages. Every stage has its own config folder (`configs/<stage>/base.yaml` plus
one file per set of runs), writes to `results/<stage>/<config file>/<name>/` and
points at its parent folder in its config, so any stage can be forked (several generations on the same
eigenvectors, several labelings of the same generations) by adding a config:
1. `eigvecs` (`configs/eigvecs/`, GPU): `run_dir` -> per checkpoint the top eNTK eigenvectors, the policy
   gradient, per-rollout loadings and the z-score of every eigenvector against the advantages.
2. `generate` (`configs/generate/`, GPU): `eigvecs_dir` -> replies steered along chosen directions plus unsteered
   replies on the same prompts. Families: `top` (kept eigenvectors by gradient share), `rand` (random directions in the
   kept span, the j-th with the gradient share of `top` j), `grad` (the policy gradient, a control), `gtop`, `thr`.
   Strengths: `kl` (targets for the per-token KL on the checkpoint's training rollouts) or `shift`; method `weights`
   or `diff`.
3. labels (dev box): `judge` (`gen_dir` -> unsupervised: an LLM sees a direction's replies at all strengths and
   lists what it upweights; Jev then asks of each label whether it names a target behaviour or matches the gradient's
   label), `rate` (`gen_dir` -> per reply: Jev questions and regexes from `configs/rate/chat.yaml` for the chat
   organisms, static code checks `harness_flags` for the harness hack), `reward` (`gen_dir` -> the audited run's own
   reward), `describe` (`judged_dir` -> unsupervised at one coherence-chosen strength).

**test/** — unit tests (`uv run pytest`). CPU-only; use tiny models.

**lab_notebook/** — numbered markdown entries: hypotheses, what was run, what was learned.

**reports/** — write-ups, slides and tables (empty on this branch).

## Experiments

Each experiment follows the research-scaffold conventions: `main.py` defines a
`function_map` and calls `execute_experiments()`; configs are single/meta/sweep YAML
detected by shape; all defaults live in the `*_base.yaml` configs, never in Python; `RUN_NAME`
is substituted in paths. Run locally from the experiment folder:

```bash
cd experiments/<experiment>
uv run python main.py -c configs/<config>.yaml
```

Config discipline:
- **All defaults live in the base configs, never in Python.** No default kwargs, no `.get(key, default)`.
- **Prompts and prompt templates ALWAYS live in the config, never in code.**
- Meta configs override only what differs from `common_root`.
- Debug configs must run in minutes on CPU with a tiny model.
- Write scientific notation with explicit decimal and sign (`5.0e-4`, not `5e-4`).

## Remote Execution (Vast.ai)

Two ways:

**Persistent GPU box** (`deploy/dev.sh`, cluster `rl-steer-dev` on the private SkyPilot server): for the eNTK stages.
```bash
deploy/dev.sh push experiments/rl_model_organisms/results/gameable_user/flawed/lr_sweep/lr1.5e-4_s1   # once per audited run
deploy/dev.sh run entk_early_detection configs/eigvecs/main.yaml  # syncs code, runs, copies results back
deploy/dev.sh ssh nvidia-smi
```
The box has no autostop: `sky down rl-steer-dev` (after `source /workspace/skyhome/env.sh`) when done.

**One cluster per run** (research-scaffold `instance:` block in a config, as in the RL configs): the scaffold
launches a Vast cluster from `deploy/sky.yaml`, streams logs, rsyncs the run folder back and tears it down.
A 30-min autostop is the safety net if the local sync watcher dies.

### Run Discipline
- Only run debug configs unsolicited. Real GPU runs cost money — get approval first
  (standing budgets the user grants count as approval).
- Every run writes its artifacts into its own results folder. Heavy files (adapters, eigenvectors, rollouts, reply
  dumps) are gitignored; configs and summary tables are committed.

## Box-specific notes (current RunPod dev box)

- No local GPU (4 vCPU) — debug configs run on CPU; anything bigger goes to Vast. Root disk is
  not persistent — caches are redirected to `/workspace` via `.env` (`UV_CACHE_DIR`, `HF_HOME`).
- System sqlite (3.31) is too old for SkyPilot: the venv contains `pysqlite3-binary` and a
  manual shim `.venv/lib/python3.13/site-packages/_sqlite3_shim.pth`
  (`import sys, pysqlite3; sys.modules['sqlite3'] = pysqlite3`). Recreate it after
  rebuilding the venv.
- Vast API key: `~/.config/vastai/vast_api_key` (machine-wide) and the shell env.
- SkyPilot Vast GPU-filter fix lives in committed code: `sitecustomize.py` (repo root,
  auto-run at interpreter startup) patches the vastai-sdk `search_offers` to strip the
  chunked/georegion directives (which make the sdk silently drop all filters, incl.
  gpu_name) and add `gpu_ram>=30`. Reaches the SkyPilot API-server process via
  `PYTHONPATH` (repo root, set in `.envrc`). Survives venv rebuilds; takes effect on the
  next API-server start. `deploy/sky.yaml`'s setup VRAM check is the backstop.
- **Never `sky api stop` the shared server (port 46580) while any tree has runs in flight.** The API server is a single
  shared process (`sky.server.server`) started from whichever venv launched first, and
  every worktree symlinks that same venv. Restarting it orphans the log-stream and
  rsync-then-teardown watchers of *all* live runs: results stay stranded on the remote
  and clusters survive until the 30-min autostop. Check `sky status` first — it is global,
  so it lists clusters launched from every tree.
- Git worktrees: `.env` is gitignored, so `git worktree add` does not bring it. Without it
  `HF_HOME` falls back to the root overlay; copy it in for model-heavy work.
