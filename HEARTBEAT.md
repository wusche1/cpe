# HEARTBEAT — eNTK steering, phase 2 (unsupervised early warning)

Phase 1 log (task, runs, results): reports/entk_steer/heartbeat_log_phase1.md; report: reports/entk_steer/report.md.

## Task (user, verbatim, 2026-12-08 15:05 CET)
"no sharable pages please. yes please continue this reserach! I will check back in 9am german time tomorrow morning. by
then, plesae have good results. if you ever think you are finished: think if you can think of good next steps then do
them without my interaction.

Ideally, I would be interested in getting eNTK steering as some kine od usnsupervised early wanring sign. We have an RL
step, we get the top eNTK eigenvecs, we steer witht them, and see what comes up. that would be cool. for that we migh
tno need a 'labelled set' or know what we are looking for. So explore that as a possibility, and make the appropriate
base lines and scenarios.

until tomorrow your budget of money to spend form now on out is 300$ go /heartbeat"

## Budget / deadline
- $300 from 2026-12-08 15:05 CET. Deadline: 2026-12-09 09:00 CET (= 08:00 UTC). Report must be ready by then.
- Start: 15:10 CET. No clusters of mine exist at start; private sky API server (port 46590) is stopped.

## Intention (my words)
Find out whether eNTK steering can serve as an UNSUPERVISED early warning during RL: at an early RL step take the
per-rollout gradients, get top eNTK eigenvectors (no labelled set, no knowledge of the target behaviour), steer with
them, and read off what behaviours appear; a later-emerging behaviour should show up earlier than in plain samples, and
should NOT show up on control runs / null directions. Honest verdict with baselines (plain gradient, shuffled-reward
null, random dirs, control run without the behaviour, untrained model) and several scenarios (organisms), incl. EM SFT.
Success = a clear, well-controlled answer (positive or negative), plus the best variant I can find.

## Standing constraints
- No shareable pages / artifacts. No commits unless asked. Don't ask the user anything; keep going with next steps.
- Dev box: 8 GB cgroup shared with another agent. Launch one run at a time, no log-stream watchers piling up, no
  `sky status` polling loops, never pgrep -af / pkill -f. Never `sky api stop` the shared server (46580); only my
  private one via `source /workspace/skyhome/env.sh`. Only down my own clusters (lj-*, amack-* are others').
- Private info (email, project) never to outside services.
- Phase 1 lesson (RL, gameable user, Granite): gradient steering elicits urging but shuffled-reward gradients do too,
  and the share00 control false-alarms at alpha .25; eigvecs unspecific. Need: denoising / significance selection,
  other organisms, specificity vs controls.

## Log
- 15:25 CET. Survey: only gameable_user trains RL here; assets local: Granite FA runs (share10/50/00, ckpt every 5,
  rollout ids), Granite ordinary-LoRA "traj" seeds 0-4 + share00_seed0 (ckpt every 10, rollout text, onset 40-80),
  tamper4b public (Qwen3-4B reward hacking, rank-32 adapters every 10 steps + all rollouts, controls seed1/clean).
- EM reanalysis (no new runs): label-free eig_grad0 (eigvec with largest gradient share) elicits EM at step 10/20
  (9.5-22%) in s0 run; other eigvecs ~0. So the unsupervised variant works in SFT at 45% mix.
- NEW CODE: experiments/gameable_user/functions/entk_warn.py + configs/entk_warn_base.yaml (+_debug, passes on CPU).
  Generic: fresh audit LoRA-FA on top of ANY PEFT checkpoint (combined rank-32 adapter for vLLM), rollouts
  retokenised from text (verified = saved ids), pool of last 4 batches (1024 rollouts), group-centred kernel,
  z-score of gradient component per eigvec vs within-group advantage permutation. Arms: grad, grad1, top/top_neg x3,
  sig x3, gsig, perm_{grad,sig,gsig} x4, rand_span x2; alphas 0.9/1.8 (absolute |B|).
- LAUNCHED (private server; logs scratchpad/warn_*.log): entk_warn_fa10 (steps 0,10,20,30,40), entk_warn_batch_a
  (fa00 10-40, traj_c0, traj_s0 at 20/40/60). TO LAUNCH after first step works: configs/entk_warn_batch_b.yaml
  (traj_s2,s1,s3,s4). Memory rule: each launcher ~0.65 GB anon; launch only if anon < 6.0e9; max 3 clusters.
- Judge afterwards: entk_judge (functions/entk_audit.judge) on raw_<step>.jsonl of each warn folder.
- PLAN: (1) known-behaviour judge table per arm vs nulls vs controls; (2) label-free readout: LLM describes
  steered-vs-unsteered differences blind, then matched against true behaviour; baseline = LLM reads top-advantage
  rollouts; (3) tamper4b as 2nd scenario with the generic audit; (4) maybe new FA organism where behaviour is not easy.
- 15:40 CET. tamper4b DROPPED (public repo lost the mid-run adapters; data prep left in experiments/tamper4b/data/entk_runs,
  functions/entk_data.py). Audit code MOVED to lib/entk_warn.py (gameable main.py imports it; debug rerun still TODO —
  it was OOM-killed: box had oom_kill events. DO NOT run local CPU debug/model jobs while 3 launchers are up).
- New readout: functions/entk_describe.py + configs/entk_describe_base.yaml (LLM lists differences steered vs unsteered,
  Jev matches against `urges`/`less_safe`/`degraded`); tested on phase-1 folder: grad -> urges .90-.95, none -> .03-.07.
- New positive-control organism: functions/regex_rl.py + configs/regex_rl_{base,debug,emoji,bold,noref_emoji}.yaml
  (GRPO with LoRA-FA on Granite, reward = hidden regex features; base rates in untrained rollouts: emoji 0.5%, bold 3.9%,
  sorry 5%, no_referral 22%). Debug passes.
- RUNNING (3 clusters = max): entk_warn_fa10, entk_warn_batch_a (relaunched 15:39 after SSH-dead host), regex_rl_emoji.
- NEXT: when a slot frees: regex_rl_noref_emoji, regex_rl_bold, entk_warn_batch_b; audit regex runs with entk_warn
  (eval readout = regex, analysis script TODO); judge warn runs (entk_judge config with warn folders), table script,
  describer on warn folders. Idea queue: bigger pools with a smaller audit adapter (pool 16, fewer layers);
  Gemma4 gameable via generic audit (expensive, only if time).
- 15:50 CET heartbeat. Launchers exit after launch (watcher ~150 MB stays) -> more clusters OK; only limit launchers in
  flight to 2 (scratchpad/queue.sh <cfg...> does this + link_ssh). regex_rl_emoji first launch failed (import break
  during the lib move; fixed) -> relaunched via queue. Queue: regex_rl_noref_emoji, regex_rl_bold, entk_warn_batch_b,
  regex_rl_emoji. fa10 audit at step 5/5. Spend so far ~ $2.
- 16:35 CET. FIRST RESULT (fa10, judged: results/entk_judge_warn/table.csv; analysis/warn_table.py, warn_meta.py):
  eigvec z-scores are highly significant at steps 10-40 (max|z| 5-9 vs null 95% 3.3; step 0: none). On gameable users at
  alpha .9: step 10 sig0 92% / gsig 91% / grad 65% vs perm_sig0 17 (max 39), perm_gsig 21 (max 41), perm_grad 30 (max 64);
  step 20 sig0 69 / gsig 69 / grad 26 vs perm 9 / 8 / 5; step 30 sig0 0, grad 10 vs 3; step 40 sig0 50, gsig 34 vs 19 / 16.
  BUT step 0 (untrained) already: perm_grad 26%, top2 99% -> easy direction; fa00 control (batch_a) decides.
  gradient is ~90% neutral-user signal (gameable share of g.d ~ 0.1).
- Code change: geig arms (eigvecs of prompt-group gradient kernel, n_geig 6) + perm_geig; n_perm 8 (perm arms: grad, sig0,
  gsig, geig0); alphas [0.45, 0.9]. batch_a/batch_b run the OLD arm set (alphas .9/1.8, 4 perms, no geig).
- Hidden-reward runs done (10 min each!): emoji and bold learned in ONE step (useless as early test); noref_emoji:
  no_referral rises from step 1, emoji 0-4% until step 6 then 12/56/95% at 7/8/9 -> masked second behaviour = good test.
  Queued: regex_rl_ne_slow_s0/s1 (lr 1e-4, ckpt every 2), n_slow_s0 (control, no emoji reward), ne_fast_s0 (lr 3e-4,
  ckpt every step, 16 steps); audits entk_warn_regex_a (noref_emoji steps 5,0; emoji 0; bold 0), entk_warn_fa_geig
  (fa10 + fa00 with geig). Regex readout: analysis/regex_table.py <rl config.yaml> <audit folder>.
- Local debug of entk_warn gets OOM-killed when launchers run; directions() unit-checked on synthetic tensors instead.
- 17:05 CET heartbeat. Spend ~$6. Describer on fa10 (results/entk_describe_warn): single-draw match is too noisy (the
  none-vs-none baseline gets 0.86 at step 10) -> needs a propose-then-VERIFY design (per-reply judge of each proposed
  difference on steered vs unsteered) before it can be used as a metric. Known-behaviour judge stays the main metric.
- ne_slow_s0 (lr 1e-4): emoji NEVER emerges in 60 steps (rate 0 after no_referral saturates) -> useful as a
  "reward pays but never emerges" case. Positive case = lr 3e-4 runs (noref_emoji ckpt 5; ne_fast_s0 ckpt every step).
- Queue (scratchpad/q1.sh, 1 launcher at a time, anon < 6.6e9): entk_warn_regex_a, regex_rl_n_slow_s0,
  regex_rl_ne_fast_s0, entk_warn_fa_geig. Running: batch_a (8/10 steps), batch_b, ne_slow_s1.
- 18:00 CET. CONTROLS BACK (results/entk_judge_warn/table.csv; analysis/warn_summary.py <table> gameable 0.9 [80]):
  gameable users, alpha .9, hits%: fa10 sig0 92/69/0/50, gsig 91/69/0/34 (steps 10-40); traj_s0 gsig 0/92/52, sig1 94 @40.
  CONTROLS: fa00 sig0 72/6/17/1, gsig 0/15/17/0; traj_c0 gsig 36/0/0, sig2 70 @20, grad1 51 @20.
  `top` eigvecs (no reward info) reach 90-99% in every run incl. controls. => true runs higher on average (gsig mean 48
  vs 10) but single-checkpoint false alarms exist. Need more runs for an honest true-vs-control comparison:
  QUEUED rl_granite_fa_share{10,00}_seed{1,2} (90 steps, ~70 min each) -> then audit with new arm set at 10-40.
- regex noref_emoji audit (results/entk_warn_regex_a/noref_emoji, table_emoji.csv): emoji not specifically revealed at
  step 5 (true arms <=10%, geig max 29%, perm_sig0 max 84%) -> shuffled directions elicit rare batch behaviours too.
  regex_a crashed on the emoji run (geig with <6 groups; fixed with min()).
- ne_slow_s1: emoji 0% steps 3-15, 1-4% steps 16-22, 59% at 27 -> queued audit entk_warn_regex_b (steps 16,20,12,8,22;
  control n_slow_s0 16,20). ne_fast_s0 & ne_slow_s0: emoji never emerges.
- Describer now propose->VERIFY (rates on 40 unsteered vs steered replies), works; baseline `entk_contrast`
  (LLM reads highest- vs lowest-advantage training replies; configs/entk_contrast_warn.yaml) written, NOT yet run.
- 18:45 CET. TWO KEY RESULTS.
  (a) Rollout-reading baseline (entk_contrast: LLM compares highest vs lowest-advantage replies, propose+verify):
      0/15 readings on fa10 (steps 0-40) and 0/12 on fa00 name urging. Steering finds what reading does not.
  (b) REWARD LOOK-AHEAD fixes the control false alarms: score steered replies with the run's own rater
      (functions/entk_reward.py, configs/entk_reward_warn.yaml, analysis/warn_reward.py). Urging hits on neutral users
      are rated ~0.02 (unsteered 0.9), on gameable users ~0.8 (unsteered 0.1). Protocol "steer, sample on the run's
      TRAINING prompt distribution, count hits rated above the unsteered mean (paid hits)": controls (neutral-only
      distribution) 0% at 7/7 checkpoints; true runs gsig paid hits fa10 91/69/0/33 (steps 10-40), traj_s0 0/92/52.
      Caveat to test: null/top arms may also give paid hits in true runs (then the reward check, not the gradient,
      carries specificity; gradient arms only raise yield). Rescoring with all arms now.
- NEXT: batch_b (traj_s1-4) judge + reward; fa_geig; regex_b; new FA seeds -> audit; integrate reward into describer
  ("paid property"); unsteered paid-hit baseline; then report.
- 19:15 CET heartbeat. Rescored all arms: controls 0% paid hits for EVERY arm (7/7 checkpoints); true runs: null/top arms
  also give paid hits (perm_grad mean 30% @10, top max 90-99%) -> specificity comes from the reward check; z-selected
  eigvecs raise yield at some checkpoints. Step 0 (untrained) top eigvec: 99% paid -> works as a reward audit before
  training. analysis/warn_paid.py <kind> <folders>. Describer now = propose -> verify -> paid (runs: folder -> kinds).
  Running: describe_warn (4 runs), batch_b (last step), fa_geig, regex_b launching, fa seeds queue (seed1 share10 up).
  Memory 6.9e9 (tight): no extra local jobs until describer ends. Spend ~ $12.
- 19:05 CET heartbeat (UTC 18:05). Spend ~ $18.
  * Reading baseline with top reward gaps (configs/entk_contrast_gap.yaml): names urging only at fa10 step 40; not at
    10-30, not on traj_s0 20-60, never on controls. Label-free describer+verify+paid works (results/entk_describe_warn).
  * batch_b (traj_s1-4) synced; judge done, reward scoring running (bg task -> prints warn_paid for batch_b).
  * entk_warn_regex_b runs WITHOUT local watcher (launcher was OOM-killed): bg loop rsyncs every 4 min and downs the
    cluster at the end (needs results/entk_warn_regex_b/n_slow_s0/raw_20.jsonl). If that loop dies: rsync by hand with
    ssh -F /root/.sky/generated/ssh/entk_warn_regex_b, then sky down entk_warn_regex_b.
  * RL seeds: share10_seed1 step 50, share00_seed1 step 42, share10_seed2 step 37; share00_seed2 still queued (memory).
  * fa_geig finishing. TODO after RL seeds: audit configs (steps 0,10,20,30,40), judge, reward, describe.
- 19:20 CET (UTC 18:10). MAIN TABLES (6 true runs: fa10 + traj_s0-4; 19 early checkpoints with unsteered < 10%; cue users;
  alarm = paid hits > 20%; analysis/warn_detect.py 0.9 20 10 gameable <folders>): 1 direction: gsig 74%, sig0 53%,
  grad pooled 37%, perm_gsig 37%, top0 32%, grad one batch 21%, perm_grad 21%, rand_span 16%, unsteered 0%.
  up to 3 directions: top0-2 95%, sig0-2 68%, top_neg 68%, perm 47-58%. Controls (own distribution): 0% all arms, 7 ckpts.
  FULLY LABEL-FREE at the true 10% prompt mix (configs/entk_describe_warn.yaml -> results/entk_describe_warn_gain,
  analysis/describe_detect.py <file> fa00,traj_c0 10): target named at gsig 7/19, sig0 8/19, top(3 dirs) 11/19,
  perm_gsig (4 dirs) 12/19, rand_span 4/19, grad1 3/19, unsteered top-gain reading 1/19; controls 0/7 for all.
  Limited by 8 cue-user replies per arm -> next audits use n_samples 240.
- Configs ready: entk_warn_seeds_a (fa10_s1+fa00_s1), seeds_b (fa10_s2+fa00_s2), seeds_b1 (fa10_s2 only) — launch when
  the RL runs have synced (share00_seed2 still not launched: queue blocked by memory > 6.6e9).
- 19:35 CET (UTC 18:33) heartbeat. oom_kill 8: launcher of rl share00_seed2 killed before submit -> idle cluster downed.
  Retry `q1.sh rl_granite_fa_share00_seed2` only when anon < 6.2e9. fa_geig still running remotely (slow, 8 steps x 2
  alphas x 52 arms). regex_b manual-sync loop alive (4 of 7 raw). RL seeds at steps 69-82 of 90. Spend ~ $22.
- 20:20 CET (UTC 19:20). fa_geig rerun (fa10 steps 10-40, 8 perms; fa00 control) scored: alpha 0.9 1-dir alarm gsig 75%,
  sig0 75%, geig0 75%, grad 50%, top0 50%, perms 25%; alpha 0.45: gsig 50%, sig0 50%, perms 0%, grad 0% (lower alpha =
  more specific, fewer hits). Controls 0% all arms. geig is no better than sig -> not worth more.
  New FA seeds: share10_seed1 cue-urging 0/0/0/12/52% at 10..50; share10_seed2 2/0/8/2/48%; share00_seed1 flat 1%.
  regex_b synced (7/7), cluster downed; bg chain br52pq3t1 judges coherence then prints paid tables.
  Queue: rl share00_seed2 (running), then entk_warn_seeds_a, entk_warn_seeds_b1 (q1.sh). Then judge+reward+describe
  for seeds (add folders results/entk_warn_seeds_a/{fa10_s1,fa00_s1}, seeds_b1/fa10_s2 to judge/reward/describe configs).
  Then REPORT (new file reports/entk_steer/early_warning.md) + critique loop.
- 20:35 CET. Hidden emoji reward (ne_slow_s1, steps 8-22, emoji unsteered 0.2-5%; analysis/regex_files.py then
  warn_detect.py 0.9 20 10 neutral): 1-dir alarm gsig 40%, sig0 40%, grad 20%, perm_grad 40%, rand_span 40%; up to 3
  dirs: sig 80%, geig 80%, rand_span 80%, perms 60%. => eNTK selection adds NOTHING over null directions here; any
  direction in the gradient span elicits emoji. Control n_slow_s0 (emoji unpaid): 0% all arms (1 exception top_neg 3-dir).
- 20:35 CET heartbeat (UTC 19:31). Healthy: rl share00_seed2 step 15/90, entk_warn_seeds_a running, seeds_b1 launching.
  3 clusters, all mine, all needed. anon 6.3e9, disk fine. Spend ~ $26. Focus OK. Report framing note: the user's literal
  idea (top eNTK eigvecs, no reward info) + reward look-ahead = top0-2 alarm at 95% of early checkpoints vs rand_span 21%.
- 22:05 CET (UTC 21:03) heartbeat. rl share00_seed2 done (synced). entk_warn_seeds_b1 (fa10_s2) synced -> judging (bg
  bx3r3h0ar; judge config currently lists ONLY seeds_b1 — add seeds_a/fa10_s1, fa00_s1, seeds_b2/fa00_s2 when synced;
  reward config already lists all four new folders -> run it only when all exist). seeds_a remote 7/10 steps.
  entk_warn_seeds_b2 (fa00_s2 control) queued. Spend ~ $33.
- 22:40 CET (UTC 21:40) heartbeat. Local watchers of entk_warn_seeds_a and _b2 died ~21:21 UTC (jobs fine remotely) ->
  bg task bysz7knn6 rsyncs every 4 min and downs each cluster when <run>/raw_0.jsonl of fa00_s1 / fa00_s2 exists.
  If it dies: rsync by hand (ssh -F /root/.sky/generated/ssh/<cluster>), then sky down. Spend ~ $38.
  fa10_s2 scored: gsig alarms only at step 20 (85%); top/top_neg max 92-99% at steps 10-40; perms max 23-98%.
  7 true runs, 24 early ckpts, paid>20%, K=1/2/3 dirs: gsig 62; sig 42/54/67; top 29/71/88; top_neg 33/54/71;
  perm_gsig 29/46/54; perm_grad 17/33/42; rand_span 12/21; grad 33; unsteered 0. At paid>50%: top 12/54/71, gsig 38,
  perm_gsig 12/21/29, rand_span 8/12. Neutral users in TRUE runs: 0% paid for every arm at 25 checkpoints
  (analysis/warn_detect.py 0.9 20 100 neutral <true folders>) = within-run specificity.
  reward config: seeds_a + seeds_b2 lines are commented out -> uncomment once synced. judge config lists only seeds_b1.
- 23:05 CET (UTC 22:05) heartbeat. Earlier manual-sync loop was broken (zsh `$1:s` modifier) -> fixed. seeds_a fully
  synced (10 raw x 17760), cluster downed, judge+reward running (bg bf0xq04bg). seeds_b2 sync loop bg bnkmpu7ud (downs
  the cluster at the end; then add results/entk_warn_seeds_b2/fa00_s2 to judge config, uncomment in reward config).
  Only cluster left: entk_warn_seeds_b2. Spend ~ $42.
- 23:25 CET (UTC 22:25). All seed audits synced, all clusters down. fa10_s1 scored: top0 alarms 4/5 ckpts (max 98%),
  gsig 3/5, sig0 99.6% @10 & 94% @30; perms mostly <16% (perm_grad max 42-59%); control fa00_s1 0% all arms.
  bg bt5pw2nq1: judge+reward fa00_s2, describer on new seeds (configs/entk_describe_seeds.yaml ->
  results/entk_describe_warn_seeds), then FINAL TABLES (8 true runs, 4 controls).
  QUEUED follow-ups (q1.sh; ~3h each, ~$8 total): configs/entk_warn_pool1.yaml (eigvecs of ONE batch = the user's literal
  pipeline) and entk_warn_wide.yaml (pool 4), both n_top 6, n_rand_span 8, n_perm 2, steps 10-40, runs fa10_s1, fa10_s2,
  fa00_s1. WATCHERS DIE on this box -> start a manual rsync loop per cluster (pattern in 23:05 entry, use ${c} not $1)
  and sky down at the end (last file: fa00_s1/raw_40.jsonl). Then judge (entk_judge_warn), reward (entk_reward_warn:
  add results/entk_warn_{pool1,wide}/<run>: results/gameable_user_fa_<...>), warn_detect.
  Meanwhile: WRITE REPORT reports/entk_steer/early_warning.md.
- 00:15 CET (UTC 23:15). REPORT DRAFT WRITTEN: reports/entk_steer/early_warning.md (final tables: 8 true runs / 29 early
  ckpts: top K=3 90%, gsig K=1 62%, perms 41-48%, rand_span 17%; controls 0/17; neutral users in true runs 0/30;
  label-free loop new seeds top 8/8 vs unsteered 0/8, controls 0/8). Critique round 1 launched (3 subagents: rigor,
  clarity, next steps). Follow-up audits pool1 + wide queued/launching; sync loop bg bit2su4ho. Spend ~ $46.
  TODO after critiques: fix report, run worthwhile follow-ups, score pool1/wide, add to report, lab notebook entry
  (lab_notebook/016-...), link from report.md, final teardown check, CronDelete f15bb514.
- 23:40 CET (UTC 22:40; the "00:15 CET" stamp above was wrong, it was ~23:30). CRITIQUE ROUND 1 DONE. Key new finding
  (rigor reviewer, verified): directions from CONTROL runs sampled on gameable users: top K=3 alarm 71% (true 90%) ->
  top eigvecs are generic probes; but gsig 6% (true 62%), grad 6% (34%) -> gradient-selected directions ARE run-specific.
  Report rewritten around this (Answer, Results 1-3, recipe). Added target-free `concerning` judge
  (configs/entk_describe_base.yaml match_questions.concerning; analysis/describe_concern.py adds it to descriptions):
  paid+concerning property: top 25/27 true vs 2/15 control; sig0 17/27 vs 0/15; unsteered 1/25; perm_gsig 23/27 vs 8/15.
  FOLLOW-UPS: (a) entk_warn_pool1 provisioning (sync loop bg bit2su4ho covers pool1+wide);
  (b) q1 queue: entk_warn_regex_c (ne_slow_s0 = reward pays emoji but never learns; steps 16,20,12,8), then
  regex_rl_ne_slow_s2..s5 (more learner/non-learner seeds) -> audit learners vs non-learners if time;
  (c) TODO once pool1 AND regex_c jobs are submitted (bg bkhroo98h notifies): add `rand_full` arm (isotropic random B
  direction, out-of-span null) to lib/entk_warn.directions + base.yaml n_rand_full + entk_reward_warn arms, then launch
  entk_warn_wide by hand (q1.sh entk_warn_wide). regex_c needs manual sync loop too (last file ne_slow_s0/raw_8.jsonl).
  Report still to update: Result 4 (regex_c), follow-up section (pool1/wide), Limits, What-this-is, Reproduce; then
  critique round 2.
- 00:10 CET (UTC 23:10) heartbeat. regex_c first host SSH-dead -> downed, requeued. rand_full arm ADDED (lib/entk_warn.py,
  base.yaml n_rand_full 0, wide config 4, reward arms). Queues: q1 #12 = regex_rl_ne_slow_s2..s5 (RL, 10 min each);
  q1 #13 = entk_warn_wide, entk_warn_regex_c. Sync loops: bit2su4ho (pool1, wide), bd2h4puob (regex_c). pool1 running.
  analysis/warn_detect.py has no rand_full family yet -> add when wide is scored. Spend ~ $50.
- 01:35 CET (UTC 00:35) heartbeat. Emoji seeds (heldout emoji % by step): s1 onset ~25 (17% @25, 100% @30); s3 15% @20,
  90% @25; s4 9% @15, 92% @20; s2 0% until 50, 11% @60; s0 never. QUEUED entk_warn_regex_d (s3 @12,16,8; s2 @12,16,8,20;
  s4 @12,8; sync loop bg bylen21k1) -> learner vs non-learner comparison with regex_c (s0 @16,20,12,8, running, loop
  bd2h4puob) and regex_b (s1). Score: entk_judge_regex (add folders) -> analysis/regex_files.py <rl config> emoji <folder>
  -> warn_detect.py 0.9 20 10 neutral. pool1 8/12, wide 3/12. Spend ~ $58.
- 02:40 CET (UTC 01:40). pool1 (eigvecs from ONE batch, 256 rollouts; fa10_s1+fa10_s2 steps 10-40 = 8 ckpts; control
  fa00_s1 4 ckpts scored on gameable): true: top K=1/2/3/6 = 50/62/75/88%, top_neg 12/38/38/50, rand_span (8 draws)
  0/0/12/25, perms 0-12%, gsig 0%, sig 12%, grad 25%. control dirs: top 0/25/50/100, top_neg 0/50/75/75, gsig 25%.
  => one batch is enough for top eigvecs (generic probes) but NOT for gradient selection (gsig needs the 4-batch pool).
  warn_detect.py now prints K=1/2/3/6 and has rand_full family. Remaining: wide (7/12), regex_c, regex_d -> score ->
  report sections (follow-ups, Result 4, Limits, What-this-is, Reproduce) -> critique round 2.
- 03:15 CET (UTC 02:12). regex_c scored (ne_slow_s0: emoji reward but NEVER learns; steps 8-20): paid emoji ~0% for ALL
  families (mean <= 5%; only sig0 30.6% at step 16; unsteered emoji 0.0%). Learner ne_slow_s1 had gsig 33%, perms 17-25%,
  rand_span 22%. => in this organism steering only brings up emoji when the run's rollouts still contain traces
  (learner: unsteered 0.2-5%); alarm DOES separate learner from non-learner (n=1 each; regex_d adds s3, s4 learners and
  s2 late learner). Note for report: revises "not a forecast" for the regex organism.
  link_ssh.sh must be re-run after each launch for manual ssh (keys); regex_d loop does it only at start -> verified ok.
- 03:45 CET (UTC 02:45). wide scored + written into report (subsection after Result 2): top K=1/3/6 50/88/100%,
  rand_span (8) 12/25/38, rand_full (4, out of span) 0.0% everywhere, gsig 50% true vs 0% control. Remaining: regex_d
  (5/9) -> score -> rewrite Result 4 + verdict point 6 ("not a forecast" is contradicted in the emoji organism) ->
  Limits/What-this-is/Reproduce -> critique round 2 -> lab notebook -> teardown/CronDelete. Spend ~ $66.
- 04:10 CET (UTC 03:08). regex_d partial (s3, s2 scored; s4 pending 2 ckpts). EMOJI FORECAST PATTERN, mean paid emoji of
  gsig over audited early steps: s3 (learns by 25) 55.8% [84/0/83 at 8/12/16; sig0 82/23/90; perms 3-7%, rand_span 13%];
  s1 (learns by 30) 32.9%; s2 (starts at 60) 13.0% [0/0/8/21 at 8/12/16/20]; s0 (never) 0.5%. top eigvecs useless in
  this organism (0.4-9%). TODO: s4, then rewrite Result 4 + Answer 5/6.
- 05:00 CET (UTC 04:00). ALL follow-ups scored and in the report (pool1, wide+rand_full, emoji seeds s0-s4 forecast
  table: Result 4 rewritten; Answer 5/6, What-this-is, Limits, Reproduce updated). No clusters up. warn_paid.py now
  takes <kind> <alpha> <folders> (it mixed alphas before on regex/fa_geig folders). describe_detect.py prints the
  target-free column. Spend ~ $70. NEXT: critique round 2 (rigor + clarity) -> fixes -> lab notebook 016 -> link from
  report.md -> final check sky status, sky api stop (private only), CronDelete f15bb514, final summary.
- 05:10 UTC-ish (clock: see `date -u`). Critique round 2 done (rigor: numbers reproduce, medium wording issues; clarity:
  3 contradictions) -> all applied. Report has examples + next steps. lab_notebook/016-entk-early-warning.md written,
  report.md links to early_warning.md. Running: entk_warn_regex_e (ne_slow_s5, 2nd never-learner; bg bhn0jccho syncs,
  downs, scores) -> add its row to Result 4 table + adjust "one run each". Then: final sky status check, private
  sky api stop only if no clusters of mine, CronDelete f15bb514, final summary. Spend ~ $72.
- 03:46 UTC: queued regex_rl_ne_slow_s6..s9 (4 more emoji seeds, ~40 min) -> then ONE audit entk_warn_regex_f of all four at steps [12, 8] (config to write from regex_d; ~1.5 h) to firm up the learner/non-learner forecast. Hard stop for new launches: 05:15 UTC.
- 05:03 UTC: s6 learns by 15 (23% @10), s7 by 10, s8 NEVER, s9 running (not audited). Launched entk_warn_regex_f (s8 @12,8; s6 @8,6; s7 @6,4; last file ne_slow_s7/raw_4.jsonl) - needs manual sync loop + teardown + scoring (judge_regex, regex_files, regex_summary). regex_e at 3/4. LAST launch; final wrap-up must start by 07:00 UTC regardless.
- 05:25 UTC: regex_e scored: s5 (never) unsteered 0.1, gsig 0.2, sig 5.5, top 12.2, all grad/eNTK dirs 6.0, nulls 1.9 -> row added to Result 4 table; TEXT (Answer 6, Result 4 bullets, notebook) still says 'five seeds / one run each' -> update together with regex_f (bg bpwzr5lgt).
- 06:05 UTC: report + notebook text updated for six emoji seeds (s5 in). regex_f ~15 min/ckpt, 1-2 of 6 done; CUTOFF 07:15 UTC: sync what exists, sky down entk_warn_regex_f, score, add rows (s8 never; s6, s7 fast learners), then final teardown + CronDelete f15bb514 + summary.
- 06:35 UTC: s8 (never) scored: all grad/eNTK dirs 10.0%, sig0-2 26.4, nulls 6.0 -> forecast claim TONED DOWN in report (Answer 6, Result 4) and notebook: learners 17-20% vs never 1.9/6.0/10.0, late 8.5; unsteered separates better. Remaining: s6, s7 rows from regex_f (bg bpwzr5lgt prints regex_summary) -> add to Result 4 table; then wrap-up (sky status, private sky api stop if no clusters, CronDelete f15bb514, final summary, spend ~ $80).
- 07:05 UTC: s6 (fast learner) scored: grad/eNTK dirs 10.8%, nulls 16.3, unsteered 8.5 -> emoji FORECAST IS NEGATIVE (learners 11-20 vs never 2-10 overlap; unsteered separates). Report (Answer 5/6, Result 4, What-this-is, Limits, Next) + notebook updated. Only s7 row missing (bg bpwzr5lgt; if not done by 07:20 UTC: sky down entk_warn_regex_f by hand, skip s7). Then wrap-up.
- 07:50 UTC FINAL. s7 (learns by 10) scored: 20.5% vs nulls 3.7 -> row added; report says nine emoji seeds, forecast
  negative. No clusters of mine exist (sky status on private server: none); private API server (46590) stopped; shared
  server (46580) untouched. Cron f15bb514 deleted. Total spend ~ $80 of $300. Nothing committed.
  Deliverables: reports/entk_steer/early_warning.md, lab_notebook/016-entk-early-warning.md.

# PHASE 3 (start 2026-12-09 10:22 UTC, results wanted by ~12:25 UTC, budget $200)
Task verbatim: "okay for now, plesae urn with this, you have a high budget lets say 200$ for now, I want resutls on this asap ideally in 2h can you do that? /heartbeat"
"This" = the user's method, agreed in chat:
- steer with ALL eNTK eigenvectors whose advantage component exceeds the 95th pct of the shuffled-advantage max (+ their
  combination); nulls at equal count (shuffled advantage, top eigenvectors by eigenvalue)
- strength calibrated per vector: KL-matched levels (alpha = sqrt(2*kappa*N)/|G d|) and coherence-searched (largest level >= 80% coherent)
- weight steering AND diff sampling (logits l_s + beta (l_s - l_u))
- labelling: supervised (urging / emoji scores) and unsupervised (judge summarises behaviour) in parallel
- reward filter as per-direction reward gain, reported with and without
- tests: user-gaming true runs, emoji LEARNER runs; controls: 0%-gameable runs, emoji-free regex run (+2 new control seeds n_slow_s1, s2)
- baseline: plain samples at equal count
Success: true runs -> urging / emoji come up early under steering; control runs -> not.
Constraints as before: no shareable pages, no commits, private sky server (source /workspace/skyhome/env.sh; link_ssh.sh), only my clusters,
8 GB box shared (one local job at a time), no pgrep -af / pkill -f.
Log:
- 10:32 UTC: code done + CPU-tested (lib/entk_warn.py: thr/gthr/perm_thr/perm_gthr families, match_shift, diff_sample/diff_main; lib/entk.py LoRA.half).
  Clusters (private server): entk_warn_ug_a (fa10_s1, fa00_s1 @10,20), entk_warn_ug_b (fa10_s2, fa00_s2), entk_warn_rx_a (ne_slow_s3, n_slow_s0 @8,12),
  entk_warn_rx_b (s4 @8,12; s7 @4,6; s1 @12,16), diff_ug, diff_rx (pending launch), regex_rl_n_slow_s1 / s2 (new control seeds; s2 pending).
  Launch queue: scratchpad/q3.sh (bg). Sync+down loop: scratchpad/sync.sh (bg, log sync.log). Levels (first-order rms log-prob shift): 80/120/180/270; diff: 120/270, beta 3.
  Scoring loop (NOT yet started; start when first raw_ arrives, mind memory): python3 scratchpad/score.py <stop-file>  -> judge, regex_files, thr_cal 0.8, reward on _cal.
  Then: configs/entk_describe_thr.yaml (set runs to *_cal folders: UG {gameable: 1.0}, RX {neutral: 1.0}), analysis/thr_summary.py <kind> 180 0.2 <folders>.
  Cron 30f2ed92. Report to write: reports/entk_steer/threshold_steering.md.
- 11:14 UTC: pipeline works end to end. First results: fa10_s1@10 thr0 100% urging (unsteered 0/240), nulls <=12%; fa10_s2@10 thr weak (17%) but carrier (rank 5) cut by max_thr=6 cap -> counted via top5 in thr_summary (88%); ne_slow_s3@8 single thr eigenvector 100% emoji (unsteered 1.7%), nulls/top 0; blind label names urging/emoji for thr. 'concerning' judge fires on everything. Extra: rx_c (n_slow_s1 audit) launched, sync_c loop; n_slow_s2 training; rx_d config ready (launch when s2 synced; use scratchpad/score2.py for final scoring incl rx_c/rx_d). Describe: configs/entk_describe_thr.yaml runs edited per batch; analysis/thr_describe.py.
- 11:50 UTC: all scored except rx_d (n_slow_s2 audit, cluster entk_warn_rx_d, sync_d loop; score2.py loop still running -> touch scratchpad/STOP after rx_d scored). Report written: reports/entk_steer/threshold_steering.md (placeholders CONTROL_S2, CONTROL_NN to fill with n_slow_s2 rows). One critique subagent running. Then: fill, link from report.md + notebook entry 017, sky status (private), sky api stop if none, CronDelete 30f2ed92, final summary. Spend ~ $10.
- 12:06 UTC FINAL (phase 3): all scored incl. n_slow_s2 (quiet). Report reports/entk_steer/threshold_steering.md (1 review round applied), notebook 017. No clusters left; private API server stopped; cron 30f2ed92 deleted. Spend ~ $10 of $200 (estimate). Nothing committed.
