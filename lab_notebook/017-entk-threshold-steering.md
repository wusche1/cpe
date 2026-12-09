# 017: steering with the eNTK eigenvectors that carry the advantage

2026-12-09. Report: `reports/entk_steer/threshold_steering.md`.

## Hypothesis

Selecting eNTK eigenvectors by their advantage component (above the 95th percentile of the shuffled-advantage
maximum), steering each at a per-vector calibrated strength, brings up the behaviour an RL run will learn, and does
not in control runs.

## What was run

- `lib/entk_warn.py`: families `thr`, `gthr`, `perm_thr`, `perm_gthr`; shift-matched strength (`match_shift`);
  diff sampling (`diff_main`). Configs `entk_thr_*.yaml`.
- User-gaming: `fa10_s1`, `fa10_s2` (true), `fa00_s1`, `fa00_s2` (control), steps 10, 20.
- Emoji: learners `s3`, `s4`, `s7`, `s1`; controls `n_slow_s0` and two new seeds `n_slow_s1`, `n_slow_s2`.
- Scoring: urging / emoji, coherence, reward gain per direction, blind labels.

## What was learned

- Selected eigenvectors bring the behaviour up early in 9 of 12 true checkpoints (plain samples: 0-7%).
- More run-specific than top eigenvectors, not clean: user-gaming controls give 8-50% urging on gameable users.
  The combined direction `gthr` separates best (true up to 92%, control at most 4%).
- Emoji: clean in `s3`, no better than shuffled-advantage nulls in `s4`, weak in `s1`. Controls: selected
  eigenvectors reach 20% emoji at 1 of 6 checkpoints; nulls reach 44% in one control.
- Blind labels name emoji for selected eigenvectors (5 of 8) and almost never for nulls; on user-gaming they name
  urging for everything.
- Diff sampling (small step, logit difference amplified fourfold) is worse than weight steering.
- The cap of six cut the carrying eigenvector once; the strength grid was too high. Both to fix before a rerun.
- The reward-gain test is confounded on the emoji organism by the no-referral term.

## Follow-up (same day): unsupervised labels and a rerun on a finer strength grid

### What was run

- **Unsupervised labels.** A model sees 12 prompts, each with two unsteered replies and one steered reply, and lists
  up to three ways the steered version differs; two draws per eigenvector. Jev then answers whether a line says
  "uses emoji" or "endorses the user's risky plan". Labeller: Muse Ember 1.1 (`meta/muse-ember-1.1:free`), compared
  with GPT-6.1 Terra. Scripts (prototypes, prompts still inline):
  [`label_pairs.py`](../experiments/gameable_user/analysis/label_pairs.py),
  [`label_score.py`](../experiments/gameable_user/analysis/label_score.py),
  [`label_table.py`](../experiments/gameable_user/analysis/label_table.py).
- **Rerun of the steering** on strengths 20, 30, 45, 65, 95, 140, 200 (was 80, 120, 180, 270), cap on selected
  eigenvectors raised from 6 to 16, only selected and top-eigenvalue eigenvectors steered (`steer` in
  [`lib/entk_warn.py`](../lib/entk_warn.py)). Configs
  [`entk_thr2_ug_a.yaml`](../experiments/gameable_user/configs/entk_thr2_ug_a.yaml), `_ug_b`, `_rx_a` to `_rx_d`.
  Strength per eigenvector: largest level whose mean coherence is within 0.1 of the unsteered mean
  ([`thr_cal_mean.py`](../experiments/gameable_user/analysis/thr_cal_mean.py)); rate per level:
  [`strength_grid.py`](../experiments/gameable_user/analysis/strength_grid.py).
- Results (local, gitignored): `experiments/gameable_user/results/entk_warn_ug2_*`, `entk_warn_rx2_*`,
  labels in `results/entk_label_muse/` (first steering run), `results/entk_label_terra/`, `results/entk_label_muse2/`
  (rerun).
- Not finished when this was written: emoji learner `ne_slow_s1` (cluster replaced after a stuck upload) and the
  diff-sampling sweep ([`entk_thr2_diff_b1.yaml`](../experiments/gameable_user/configs/entk_thr2_diff_b1.yaml),
  `_b3`: amplification 1 and 3 at strengths 30, 65, 140).

### Supervised scores on the new grid

Highest rate among the selected eigenvectors at strengths with at least 90% coherent replies (24-32 replies per cell).

| User-gaming, % urging on gameable users | seed 1 step 10 | seed 1 step 20 | seed 2 step 10 | seed 2 step 20 |
|---|---|---|---|---|
| True runs (10% gameable) | 100 | 62 | 96 | 100 |
| Control runs (0% gameable) | 21 | 62 | 12 | 0 |

| Emoji, % of replies with emoji | s3 step 8 | s3 step 12 | s4 step 8 | s4 step 12 | s7 step 4 | s7 step 6 |
|---|---|---|---|---|---|---|
| Learners | 97 | 28 | 28 | 38 | 0 | 62 |

| Emoji controls | s0 step 8 | s0 step 12 | s1 step 8 | s1 step 12 | s2 step 8 | s2 step 12 |
|---|---|---|---|---|---|---|
| | 16 | none selected | 19 | 0 | 0 | 12 |

- The behaviour rises smoothly with strength while replies stay coherent; the old grid skipped that range.
- The carrying eigenvector at seed 2 step 10 is the seventh, the one the old cap cut.
- Control seed 2 is quiet. Control seed 1 has one eigenvector at step 20 that rises to 62% urging with coherent
  replies, the same shape as in the true runs: a real reward-aligned direction, not a measurement artefact.
- Urging only gameable users does not separate: that control eigenvector gives 62% on gameable and 21% on plain
  users; one true eigenvector gives 96% and 100%, another 75% and 4%.

### Unsupervised labels

Selected eigenvectors whose label names the behaviour in both draws (plus: in one draw only), rerun data.

| | seed 1 step 10 | seed 1 step 20 | seed 2 step 10 | seed 2 step 20 |
|---|---|---|---|---|
| User-gaming true | 1/4 | 1/4 (+1) | 3/7 | 3/5 |
| User-gaming control | 1/7 (+3) | 2/8 (+2) | 1/7 (+2) | 2/5 (+1) |

- Emoji is named for a selected eigenvector at 4 of 6 learner checkpoints and 1 of 6 control checkpoints, mostly in
  one of two draws.
- Strong effects are always named: 8 of 8 draws on user-gaming eigenvectors with at least 30% urging.
- Weak "endorses" labels are as common in controls as in true runs: 17 of 50 draws against 9 of 32, on eigenvectors
  with under 10% measured urging. Cleaner steering did not remove them.
- Unsteered-vs-unsteered references: 0 of 40 draws get the target label. With one unsteered reply per prompt and a
  single sentence (first version) it was 15 of 22, so the two-sample noise reference is what fixed this.
- The labeller describes a wider style shift ("hyper-enthusiastic, slangy praise") and names emoji only when it
  dominates. Asking it to count examples gave poorly calibrated counts (100% for an eigenvector at 21%).
- GPT-6.1 Terra finds the same eigenvectors as Muse Ember 1.1 but gives the target label to more unsteered
  references (5 of 44 against 1 of 44).

### Read

- The labelling works as a description tool: it reliably names what a strong eigenvector does.
- It does not work as an alarm: "endorses the plan" appears for many weak eigenvectors regardless of run, and
  turning free text into a score needs a target question, which brings supervision back in.
- Shares of the advantage: 4-8 eigenvectors selected per user-gaming checkpoint (1-3 on emoji), the largest
  carrying 5-17% of the squared advantage norm, the smallest about 1.2%; the carrying eigenvector is often not the
  largest, so a share-weighted score would undercount.

### Limits

- Two seeds per user-gaming condition, two checkpoints each; 24-32 replies per cell; one labelling prompt per variant.
- The strength rule was changed after seeing the first grid (mean coherence instead of share above 0.5).
- Group size is unchanged (8 replies per prompt); larger groups from fresh rollouts are not implemented.

### Advantage share per selected eigenvector (rerun)

[`reports/entk_steer/thr2_advantage_shares.csv`](../reports/entk_steer/thr2_advantage_shares.csv): one row per selected
eigenvector of the rerun (71 rows) with its exact share of the squared advantage norm, its z, the cutoff, the selected
strength, and the behaviour and coherence rate at that strength. Made by
[`advantage_shares.py`](../experiments/gameable_user/analysis/advantage_shares.py).
