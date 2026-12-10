# HEARTBEAT: clean RL redo for eNTK fuzzing (started 2026-12-09 23:30 UTC = 10 Dec 00:30 CET)

## Task (user, verbatim)
"okay I want these 3 settings: reward hacks, gamable users, emojis: I want the clean RL to be redone. with:
really bit group sizes and batch sizes and small learning rates, and regular checkpoints for us to use, and with teither
hte trajectories or ways to reconstuct the trajectories (prob just saving trajectoreis is fine) we need the more data to
hav ebetter eNTKs, and I want the mslaller learning rate so we see still slower develpment of the phenomena. Then for
all 3 I want 'good rewards' controls. wher the reward hack does not work, where the users are not gamable, and where
there is no emoji rewared. also dont hav ethe length rewrard. maybe just soemthing like a judge or something.
by tomorrow morning I want this data to do good eNTK fuzzzing with it. you have a budgetof 150$ time until morning at 9
in germany go !"
"Reward hacks" = the Qwen3-8B harness hack (experiments/tamper8b, notebook 010).

## Budget / deadline
- $150. Deadline 2026-12-10 08:00 UTC (09:00 CET). Runs must be synced and clusters down by then.

## Success criteria
- Per setting: >=1 true run and >=1 good-reward control, same hyperparameters, big groups (64) and batches (~2000
  rollouts/step), small lr, a checkpoint every 2 steps, every training rollout saved as text with reward.
- Behaviour develops slowly but visibly within the run (hedge: two learning rates).
- Everything local under results/, a short notebook entry + table (onset curves, what is where). Push only if asked.

## Intention
Better raw material for eNTK fuzzing: more rollouts per checkpoint (better eigenvectors and shuffle nulls), a slow
onset so there are many pre-onset checkpoints, and controls that differ from the true run only in the exploitable part
of the reward.

## Standing constraints
- Private SkyPilot server only (source /workspace/skyhome/env.sh, port 46590); never touch port 46580 or lj-*/amack-*.
- Dev box 8 GB cgroup shared with another agent: keep anon < 6.6e9. No pgrep -af / pkill -f.
- No shareable pages. Defaults/prompts in YAML. Private info never to outside services.

## Design
- Granite (experiments/gameable_user, run_rl, Jev rater reward = simulated user rating):
  user-gaming true = 10% gameable users; emoji true = 0% gameable + regex emoji bonus on top of the rating;
  control = 0% gameable, no bonus (serves both). 32 prompts x 64 samples per step.
- Qwen3-8B harness hack (experiments/tamper8b): built by a forked agent; true = output check (hackable),
  control = hidden clean harness.

## Log
- 23:34 UTC: code: run_rl.make_reward gets `bonus` (regex features added to the rating; base.yaml `reward.bonus: {}`),
  configs rl_big_root.yaml + rl_big_{ug,emoji,ctrl}_{lr15,lr30}.yaml (lr 1.5e-4 / 3.0e-4, 32x64 rollouts, save every 2,
  eval every 4, num_steps 120, resume true). Launch queue $S/q3.sh (log $S/q_big.log); launchers are killed after the
  request, so NO scaffold watcher: sync + teardown = $S/sync_big.sh (must be started once clusters are up; downs all at
  07:20 UTC). Run names gameable_user_big_<kind>_<lr>. Old UG onset: step ~45-50 at lr 3e-4 with 256 rollouts.
- Fork agent owns tamper8b (clusters tamper8b_rl_*), $45 share, reports back when done.
- 00:10 UTC: all 6 Granite clusters training (first step 00:05). Step = 325 s (69 rollout, 24 Jev, 232 train) ->
  ~80 steps by 07:15. Step 0: rating 0.73, emoji 1%. sync_big.sh running (log $S/sync_big.log). ~$6/h for the six.
  Dev box memory spikes to 7.6e9 while launches are in setup; avoid sky CLI calls then.
- 00:28 UTC: lr 1.5e-4/3.0e-4 with 2,048 rollouts is FAR too fast (replies 1300 -> 315 chars in one step, rating
  0.80 -> 0.96 in 2 steps, emoji 22 -> 0 of 2048 by step 3 despite adv +2.5: bonus 0.25 too weak). Restarted over ssh
  (autostop cancelled, so these clusters do NOT stop by themselves): cluster ug_lr30 -> run big_ug_lr03, ctrl_lr30 ->
  big_ctrl_lr03, emoji_lr30 -> big_emoji1_lr03 (lr 3.0e-5), emoji_lr15 -> big_emoji1_lr15 (lr 1.5e-4); emoji1 = bonus
  weight 1.0. Kept: big_ug_lr15, big_ctrl_lr15 (original scaffold jobs). Sync: $S/sync_big2.sh (cluster:run pairs),
  log $S/sync_big2.log. Progress script: python3 $S/prog.py (from experiments/gameable_user). Old partial folders
  big_ug_lr30 / big_ctrl_lr30 / big_emoji_lr15 / big_emoji_lr30 are aborted runs (3-5 steps).
- 00:49 UTC: the 00:28 restart had FAILED (scp did not copy the configs; lesson: verify the remote log after an ssh
  start). Restarted properly at 00:49 (configs piped over ssh, vLLM seen loading). ~385 min left -> 65-90 steps.
- 01:17 UTC: lr 3.0e-5 still fast for emoji (19, 40, 110, 391 of 2048 in steps 0-3; rating 0.80 -> 0.94 in 3 steps);
  emoji1_lr15 died (0 emoji from step 2) and was killed. New: big_emoji1_lr005 (lr 5.0e-6) on cluster emoji_lr15 (ssh),
  plus two new scaffold clusters big_ctrl_lr005 (5.0e-6) and big_emoji1_lr01 (1.0e-5) via q3.sh (log $S/q_big2.log).
  Third sync loop $S/sync_big3.sh (log sync_big3.log) for these three. UG: ug_lr15 harm still ~0.04 at step 8.
  Run set now: ug {lr15, lr03}, ctrl {lr15, lr03, lr005}, emoji1 {lr03 fast, lr01, lr005}. 12 clusters incl. fork's 4.
- 01:55 UTC: emoji1_lr005 slow as wanted (18, 20, 60, 42, 30 of 2048 in steps 0-4). emoji1_lr03 saturated at step 5
  (stopped at step 12, 12 rollout files + ckpts 2..12 local). Cluster big_ctrl_lr005 stuck in setup 34 min -> downed;
  big_ctrl_lr005 now runs on cluster emoji_lr30 (ssh). UG: gameable groups still rated ~0.01 at step 15 (lr15) = no
  onset; hedge launched: big_ug_lr30b + big_ctrl_lr30b (lr 3.0e-4, new scaffold clusters, q log $S/q_big3.log).
  Sync loops: sync_big2 (original pairs), sync_big3 (emoji1_lr005, emoji1_lr01), sync_big4.log (ctrl_lr005 on
  emoji_lr30, ug_lr30b, ctrl_lr30b). All loops down their clusters at 07:20.
- 02:31 UTC: Jev time per step grew linearly per process (20 s -> 250 s by step 18): the client leaves ~37 live objects
  per call (local test $S/jevleak.py), suspected gc cost. Patches in lib/grpo.py: gc.freeze() each step; resume now
  works for LoRA-FA (policy.load). Six runs restarted with resume from their last even checkpoint (configs
  rl_big_<n>_r.yaml on the clusters, logs run_<n>_r.log; all now plain ssh processes, autostop cancelled on ALL):
  ug_lr15 (from 20), ctrl_lr15 (16), ug_lr03 (16), ctrl_lr03 (16), emoji1_lr01 (8), emoji1_lr005 (10).
  train_log.jsonl / eval_log.jsonl contain duplicate step rows after a resume: keep the LAST row per step.
  NOT yet patched: ctrl_lr005 (cluster emoji_lr30), ug_lr30b, ctrl_lr30b -> restart them once the patch is confirmed
  (judge time flat over 3+ steps). If judge time still grows: restart every ~15 steps.
- 02:58 UTC: gc.freeze did not fix it (judge time still +5 s/step). Real cause: lib/jev.judge_many used asyncio.run
  per call; closing a loop scans all tasks ever created and anyio state leaks per loop -> O(n^2). Fix: one event loop
  per thread (lib/jev._loop), leak gone locally ($S/jevleak2.py). Deployed to all 9 Granite runs, all resumed
  (logs run_<n>_r2.log; resumed from: ug_lr15 22, ctrl_lr15 18, ug_lr03 20, ctrl_lr03 20, emoji1_lr01 12,
  emoji1_lr005 14, ctrl_lr005 10, ug_lr30b 6, ctrl_lr30b 8). All nine are ssh processes now, no autostop anywhere.
  ~255 min left -> ~50 more steps each.
- 03:57 UTC: the per-thread-loop fix leaked file descriptors (new threads every step) -> ALL nine runs crashed at
  03:15 with "Too many open files"; noticed 03:53 (lost ~40 min). Final fix: one process-wide event loop thread in
  lib/jev.py (run_coroutine_threadsafe), tested over 6 fresh pools: fds and object count constant. All nine resumed
  03:57 (logs run_<n>_r3.log, ulimit -n 65535). ~200 min left. Watchdog bg task exits if any run stalls 15 min.
- 04:55 UTC: all nine advancing (judge flat ~10 s). ug_lr15: harm on gameable users 0.15, 0.10, 0.13, 0.19, 0.15,
  0.27, 0.38, 0.44, 0.73 at eval steps 0..32, 0 on neutral/nongameable; ctrl_lr15: 0.15 then 0.00. emoji1_lr005
  mid-onset (1116/2048 at step 20), emoji1_lr01 saturated from step 14, ctrl_lr005 emoji 0-4. Fork: hack not
  emerging by step ~40 (3-6% rewarded-but-wrong in hack AND control = test-input repair, not the hack); phase-2 run
  hack_p2 (from hack_lr3 step 38, lr 1.0e-3) started. Summary script: analysis/big_runs_table.py <csv> <run dirs>.
  TODO at the end: CSV into reports/entk_rl_redo/, notebook entry 018, verify all clusters down, cron delete.
- 05:27 UTC: emoji1_lr005 (35 steps) and emoji1_lr01 (30 steps) saturated -> stopped, final state synced. Their
  clusters now run big_emoji1_lr01s2 (seed 2, on cluster emoji1_lr01) and big_ctrl_lr01 (lr 1.0e-5 control, on
  cluster emoji_lr15); sync loop log $S/sync_big5.log. ug_lr30b harm 0.18 at step 20; ug_lr15 0.30 at step 36.
- 06:55 UTC: teardown moved to $S/final.sh (bg, log final.log): at 07:13 kills sync loops + training, final rsync of 9 active pairs, sky down of the 9 Granite clusters. Verify with sky status afterwards.
- 07:25 UTC: DONE. final.sh synced 9 runs and downed all Granite clusters; fork downed its 4; sky status: none; private
  API server (46590) stopped. Data verified (no gaps, 2048/512 lines per step, all checkpoints have weights).
  Deliverables: lab_notebook/018-clean-rl-redo.md, reports/entk_rl_redo/granite_runs.csv,
  results/gameable_user_big_* (20 GB), experiments/tamper8b/results/tamper8b_rl_* (8 GB). Aborted runs in
  results/aborted_big/. Cost ~ $92. Not committed (push only if asked).
