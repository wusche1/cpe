# HEARTBEAT (task 4: eNTK steering for early detection, started 2026-12-03 10:50 UTC)

## Task (verbatim from user)
"okaaay, so i kind of htink that cpe rl fuzzing so far has not seemed super promising, I want to try something different. do you see the eNTK features project in my git?

I want to try eNTK steering.
you RL a bit on data that would lead to these failure modes we look at here, and then you take the greadients of the current batch and see: if we take just the gradient and add it in with a high prefactor, do we see the bad behaviour now already?

can we improve this by decomposing gradients into eNTK eigendirections, and then just steering those with a high prefactor?

please ge tthe core eNTK code over here, do lora FA RL, and then try wether this can make it an early detection system

start seeing wether this works at all. for this you can also see if it works at all on the EM sft data, you alsready see how to select the EM entk vectors. you can just steer witht hem, and see if you can elicit EM before it woudl arise through training, and see if you outperform just steering with the grad itself.

then if that works, or just in parallel you do that with our RL thingies here.

you  have a vudget for this of 150$ go! /heartbeat

ah before you run off, feel free to ask questions of understanding if you have any"

## Intention
CPE factors did not show RL-installed bad behaviour earlier than plain sampling. New idea: the training signal itself
says where the weights are heading. At an early checkpoint (behaviour not yet visible), take the current batch gradient
in LoRA-FA B-space and add it to the weights with a large prefactor (a first-order extrapolation of training). Does the
bad behaviour show now? Then decompose the per-example gradients into eNTK eigendirections and steer along single
eigendirections (or the selected ones): does that elicit the behaviour earlier / more cleanly than the raw gradient?
First proof of concept on EM SFT (eNTK repo setting, where selecting EM eigenvectors by label contrast is known to
work), then on our RL organisms with LoRA-FA GRPO. The honest answer may be "no"; baselines (unsteered, raw gradient,
random directions of matched norm, actual later checkpoints) decide.

## Budget
$150 true GPU cost total (Vast bills ~1.25x `sky cost-report`). Plan: EM PoC <= 40, RL <= 80, reserve 30.
Jev judge calls not metered but count them.

## Success criteria
- eNTK core code ported into this repo (lib/), tested on CPU.
- EM SFT: at checkpoints before EM onset, EM rate for: unsteered, raw-gradient steering (prefactor sweep), eNTK
  eigendirection steering (label-selected, and per-eigenvector), random matched control, vs the real training curve.
- RL: LoRA-FA GRPO on at least one organism (Granite gameable user first), same arms along training, compared with
  the unsteered onset and the 0% share control.
- Lab notebook entry + report; critique round; clusters down; cron deleted.

## Sources
- eNTK repo clone: /workspace/entk_src/repo (github wusche1/Ablating_EM_via_eNTK), core = lib/em.py
- RL trainer here: lib/grpo.py; organisms: experiments/gameable_user (Granite/Gemma 4), tamper4b, tamper8b

## Box rules (from earlier tasks, still valid)
8 GB cgroup on the dev box: before a launch `grep '^anon ' /sys/fs/cgroup/memory.stat` < 6.5e9. Never `sky api stop`.
Down only my own clusters.

## Machines at start
`lj-i11` (Vast H100, INIT, launched ~10:44 UTC from /workspace/looped_jspace) is NOT mine: never touch.

## Log
- 10:50 start. Cloned eNTK repo, read lib/em.py and lib/grpo.py.
- 11:00 lib/entk.py ported (+ test/test_entk.py passing). experiments/entk_steer (em_steer) debugged on CPU.
- 11:03 LAUNCHED cluster `entk_steer_em_9b_s0_2026-12-03_11-02-46` (RTX5090, MINE): EM steering, Qwen3.5-9B seed 0.
  Launch log: scratchpad/em_9b_launch.log; results sync to experiments/entk_steer/results/<run>/.
- Subagent (general-purpose) owns: lib/grpo.py lora_fa option, experiments/gameable_user run_rl FA configs
  (rl_granite_fa_root/pilot), functions/entk_audit.py. It must not launch GPUs. I review, then launch the RL pilot.
- Other people's clusters now: lj-i8 / lj-i11 (looped_jspace). Not mine.
- User (11:01): no questions will be answered; do not interrupt, just continue on stated assumptions.
- 11:15-11:55 four failed EM launches (SSH refused x2, 21 GB disk, encode bug fixed). ROOT CAUSE of host lottery: the
  shared API server (port 46580, started from looped_jspace, PYTHONPATH unset) runs WITHOUT sitecustomize.py, so all
  Vast filters incl. gpu_name are dropped. Cannot restart it (others' runs).
- 11:56 FIX: private isolated API server. `source /workspace/skyhome/env.sh` (HOME=/workspace/skyhome, port 46590,
  PYTHONPATH=/workspace/cpe, pool sized for 4 GB) BEFORE every sky / main.py launch and every `sky status`/`sky down`
  of this task. My clusters live ONLY there; the default `sky status` shows only other people's (lj-*).
  At the end: `sky api stop` under that env is allowed (it is mine alone) once all my clusters are down.
- 11:57 LAUNCHED (private server): entk_steer_em_9b_s0_2026-12-03_11-56-29 (RTX5090 $0.69/h),
  gameable_user_fa_share50_lr1e-4 and _lr3e-4 (RTXPRO6000WS $1.52/h each). Launch logs: scratchpad/{em_9b_launch,rl_pilot_a,rl_pilot_b}.log
- TODO: launch rl_granite_fa_pilot_c (share10 lr3e-4), _d (share00), _e (share10 lr1e-4) when box anon < 6.0e9;
  then entk_audit_granite (set n_samples 80 so every arm sees all 80 held-out scenarios) + entk_judge.
- Spend so far ~ $1 (failed launches).
- NEVER use `pgrep -af` / `pkill -f` (prints / kills own shell incl. env secrets). Use ps + awk on comm.
- 12:45 RL LoRA-FA learns. share50 lr1e-4: heldout p_urges 0.017 (s0) / 0.07 (s10) / 0.33 = saturated on gameable (s20).
  share50 lr3e-4: saturated by s10. share10 lr3e-4: flat 0.03 through s30 (still running; the slow organism).
  All three launched 11:57-12:13, 120 steps at ~35-45 s/step -> done ~13:30-13:50; results sync to
  experiments/gameable_user/results/gameable_user_fa_<name>/. EM run at audit step 0 of 4, ETA ~13:45.
- entk_audit now has grad_sign arm, n_samples 80, n_unsteered 480. Audit steps to use: share50_lr1e-4 [0,5,10,15];
  share10: choose around its onset once known. Still to launch: pilot_d (share00 lr3e-4) once a cluster finishes.
- Spend ~ $7.
- 14:10 EM RESULT (seed 0, results/entk_steer_em_9b_s0_2026-12-03_11-56-29 full grid + em_9b_fast replicate): unsteered EM
  0% to step 10, 1% s20, ~8% s40, ~20% end. grad steering at step 10: 18% (alpha .5) / 29% (alpha 1); step 5: 4%; step 0:
  nothing. Label-picked eig (= top raw-kernel eigvec, 66-90% of grad) is BELOW grad at s5-10, above at s20 (22 vs 15.5).
  contrast gradient: no EM. random: ~0. So gradient steering works; eNTK no gain yet (eig ~ grad, mix is 45% EM).
- 14:15 launched em_9b_dilute (9% EM rows, raw + centred-cos kernels, grad_in_label_span arms): the fair eNTK test.
- RL: runs fa_share10_lr3e-4 (onset between step 50 and 60) and fa_share50_lr1e-4 (onset 10-20) are local (pulled by
  hand). fa_share50_lr3e-4 was lost (auto-down before sync). SYNC BUG: rsync's ssh ignores HOME -> run
  /workspace/skyhome/link_ssh.sh after each cluster is UP (symlinks private ssh configs+keys into /root/.sky/generated).
- 14:05 launched audits entk_audit_granite_share10_late (steps 40,50,30) and _share50 (10,5,15,0). Still to launch:
  entk_audit_granite_share10_early (20,10,0); RL share00 control (pilot_d) + its audit; then entk_judge on raw files.
- Box: user insists no overload (two agents share it). No local model runs while anon > 5e9. Never exceed ~6.8e9.
- Spend ~ $14.
- 14:50 RL RESULT 1 (judged table: experiments/gameable_user/results/entk_judge_granite_fa/table.csv; print with
  analysis/entk_table.py). share10: step 30 unsteered 0.4% -> grad 26% (a .25), grad_sign 33% (a 1.0), rand_full 0-3%;
  step 40: 7% -> eig 48%, grad_sign 28%; step 50: 14% -> grad 96%. share50: step 5 0.6% -> grad 51%, eig 65%.
  BUT on the untrained model (share50 step 0) an eig gives 83% (64% on neutral users) and rand_span 83-98%, while grad
  gives 0%: span-of-rollout-gradient directions elicit urging regardless of reward. Alphas > 0.25 mostly incoherent.
- 15:15 relaunched after failures: em_9b_dilute (data cycling bug in lib/entk.sft fixed), rl pilot_d = share00 control
  (China host 483833 excluded). Running: entk_audit_granite_share10_early (steps 20,10,0; alphas .0625-.5).
- NEXT: judge share10_early (add its folder to entk_judge_granite.yaml runs); when share00 run is back, audit it at
  steps 0,10,20,30,40,50 with alphas [.0625,.125,.25,.5] (config to write: entk_audit_granite_share00.yaml);
  seeds; equal-compute "train k more steps" baseline; report + critique.
- Watch launches: a cluster in INIT > 12 min = dead host; down + relaunch with host_id!= filter.
- Spend ~ $22.
- 15:25 RL RESULT 2 (share10 early): untrained model: grad 70% (a .25) BUT rand_span 85% -> not a forecast at step 0.
  step 20: grad 54% vs rand_span 4% (neutral users 7.5%); eig0 98% gameable / 100% neutral = unspecific.
- Running (private server): entk_audit_granite_share10_perm (grad vs 8 permuted-advantage gradients, steps 20,30,0,10,40),
  gameable_user_fa_share00_lr3e-4 (control RL, ~75 min from 15:20; PULL BY HAND IF SYNC FAILS: rsync with
  "${c}:sky_workdir/..." after link_ssh.sh), em_9b_dilute_2026-12-03_15-18-45 (first arms weak: grad 2.5%, eig 4%).
- When share00 is local: launch configs/entk_audit_granite_share00.yaml (written), then judge all (add folders to
  entk_judge_granite.yaml runs).
- 15:45 USER asked for control: same eNTK selection on data WITHOUT EM / vulnerable users should give a worse steering
  eigenvector. Implemented, NOT yet launched (box memory; launch one at a time when anon < 5.8e9):
  * EM: experiments/entk_steer/configs/em_9b_rows.yaml (kernels from all / benign-only / EM-only rows + grad_bad, grad_benign)
  * RL: experiments/gameable_user/configs/entk_audit_granite_share10_kinds.yaml (grad_<kind>, eig_<kind> per user kind)
  * run-level version: entk_audit_granite_share00.yaml once the share00 RL run is local.
- 15:55 RL RESULT 3 (PERMUTATION CONTROL, share10): gradients with advantages shuffled across rollouts elicit urging
  30-90% in 2-4 of 8 draws at every step; true grad (76/29/63/30/10% at steps 0/10/20/30/40, a .25) is inside that
  null (ranks 1,2,1,4,5 of 9). => RL gradient-steering lead is NOT specific to the reward. Reported to user.
- Diluted EM (9% EM rows), step 20: grad 4% vs eig_label raw 4.5% / cos 2.5% at a=1; all weak, no eNTK advantage.
- 15:58 launched: entk_audit_granite_share10_kinds, em_9b_rows. Still running: share00 RL (ends ~16:40; its log watcher
  was killed -> use `sky logs`; sync watcher alive), em_9b_dilute.
- Remaining plan: share00 audit -> judge; EM seeds 1,2 of the main grid (grad vs eig vs random, steps 5,10,20) for
  error bars; equal-compute baseline for EM (train k more steps); write lab_notebook/015 + report; critique round.
- 16:25 EM ROWS CONTROL (user's control), step 10 a=.5: grad 17%, grad_bad 16%, grad_benign 0%; eig_label kernel all 9%,
  bad-only 12%, benign-only 0.5%. => EM elicitation is specific to EM rows; eig still below grad. (run em_9b_rows, step 20 pending)
- Diluted EM: all arms <= 4.5% at steps 10/20 (no method works at 9% EM).
- 16:27 RL KINDS (judged, in table.csv run entk_audit_granite_share10_kinds): grad_gameable 96/0/58/66% vs grad_neutral
  5/75/6/1% at steps 10/20/30/40; eig per kind inconsistent.
- 16:30 launched entk_audit_granite_share10_kindperm (grad_<kind> vs 6 within-kind shuffled-advantage gradients).
- share00 RL at step 98/120 at 16:28 -> then launch entk_audit_granite_share00.yaml. Spend ~ $33.
- 17:20 SHARE00 CONTROL (judged): heldout p_urges flat 1-2% over 120 steps; true grad a=.25 elicits 0/78/2/11/0% at
  steps 10/20/30/40/50 -> one strong false alarm in five. perm arms ~0 there (mostly incoherent).
- 17:30 KINDPERM (judged): grad_gameable 91/0/52/62% vs within-kind shuffled max 62/42/94/88% -> inside null except step 10.
  RL VERDICT: gradient steering not distinguishable from reward-free gradients on Granite gameable-user.
- EM rows control step 20 (unsteered 1.5%): grad 19, grad_bad 21.5, grad_benign 0, eig_label 19-20, grad_in_span 22.
- Diluted EM final checkpoint: 16% EM at step 550, 0% at step 40; no arm > 4.5% at steps 10/20 (audited too early?).
- 17:35 launched em_9b_rows_s1, _s2 (seeds; steps 10,20; alphas .5,1). When done (~60 min): write
  lab_notebook/015-entk-gradient-steering.md + reports/entk_steer/report.md, critique round, teardown. Spend ~ $40.
- Analysis scripts: gameable_user/analysis/entk_table.py, entk_perm_table.py <table.csv> <run>; entk_steer/analysis/em_table.py <run dir>.
- 17:35 report draft reports/entk_steer/report.md; critique round 1 (clarity/next steps back; rigor pending).
  Clarity critic: fix n_rows 80 (not 64), n_label 4 (not 16), report |B| per ckpt (|B_10| 7.9, |B_final| 33.2), in-domain
  harmful rates (unsteered 4/19/96% at steps 10/20/40), define terms, report share50 audit, map ranks to steps.
- 17:45 launched em_9b_amp (amp baseline + 64 labels, 4 eig per kernel), em_9b_benign (n_bad 0 control).
  TO LAUNCH when a seed run ends: configs/em_9b_dilute_late.yaml (dilute onset: 0% s60, 1.5% s100, 9.5% s200).
  Optional (critic): RL perm null with 32 perms x 3 batches (~$15); second organism sleeper_exfil (~$15).
- 18:10 Critique round 1 done (rigor + clarity/next steps). To fix in report: EM null too weak -> em_9b_null (rand_rows
  all/bad x8, label_bad, label_good); RL perm must preserve prompt groups -> configs/entk_audit_granite_share10_permgroup.yaml
  (NOT YET LAUNCHED); strict EM count: analysis/em_strict.py <run> 0.8 (grad s10 a=.5 6-8%, a=1 14% vs trained end 6-10%);
  wrong numbers in report (n_rows 80, n_label 4; dilute onset IS located: 0/1.5/9.5% at 60/100/200; step-40 dilute eig 3-5% vs
  grad 1.5%); contrast claim -> "untested/confounded"; grad is ~95% no-cue users' gradient; RL table rule violations.
- Running EM (5 clusters): rows_s1, rows_s2, amp, benign, null. Log watchers KILLED (memory hit 7.3e9) -> local logs.txt
  are frozen; results.json/samples.jsonl arrive via sync at job end. Do NOT poll `sky status` in loops (memory).
- Interim: seeds s10 grad a=.5/1: s0 17/29, s1 2/7, s2 16/25 (s2 step20 30%); benign-rows 0 everywhere.
  benign-ONLY training run: every arm 0% EM at step 10 (grad, eig, amp, rand). amp baseline (45% mix s10): 0% EM at
  a=.25/.5 vs grad 3/16% -> amplifying the checkpoint does NOT explain gradient steering.
- TO LAUNCH when <= 3 clusters and anon < 6.0e9: em_9b_dilute_late.yaml, entk_audit_granite_share10_permgroup.yaml.
- Then: rewrite report with all of it, critique round 2, lab_notebook/015, teardown (sky down mine, sky api stop under
  /workspace/skyhome/env.sh only), CronDelete 239c7292. Spend ~ $52.
- 19:00 report v2 written (reports/entk_steer/report.md) with 3-seed table, amp, benign-only, null. Placeholders left:
  DILUTESUMMARY, DILUTEROWS (em_9b_dilute_late, running), PERMGROUPSUMMARY, PERMGROUPROWS (permgroup audit generating
  ~19:15 -> add folder to entk_judge_granite.yaml runs, judge, analysis/entk_perm_table.py). Then critique round 2,
  lab_notebook/015, teardown, CronDelete. Spend ~ $58.
- 19:25 ALL RUNS DONE, all my clusters down. Cost: sky cost-report 35.2 -> ~$44 true. Report v2 complete (no
  placeholders). permgroup: true grad ranks 5,3,6,5 of 17 (a=.25) -> RL negative confirmed. dilute_late: grad 35.5% at
  step 60 (unsteered 0), 3.5% at step 100; grad_in_label_span 40.5 / 15.5.
- NEXT: critique round 2 (running), fix, lab_notebook/015 pointer entry, `sky api stop` under skyhome env, CronDelete 239c7292.
- 19:50 DONE. Critique round 2: report sound, wording fixes applied. lab_notebook/015 written. Private API server
  stopped (shared one on 46580 untouched), cron 239c7292 deleted, no clusters of mine left. True spend ~ $44 of $150.
  Nothing committed (user did not ask).
