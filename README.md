# RL steering

Early detection of reward problems in RL runs by steering along eNTK eigenvectors.

- `experiments/rl_model_organisms`: GRPO runs with a flawed reward and good-reward controls (user-gaming, emoji,
  harness hack).
- `experiments/entk_early_detection`: per checkpoint, eNTK eigenvectors scored against the advantages (stage 1),
  steered replies (stage 2), supervised and unsupervised labels (stage 3). Each stage points at its parent folder,
  so stages can be forked freely.
- `lib`: GRPO, eNTK base code, generation, judges.

See `CLAUDE.md` for the layout and how to run things, `lab_notebook/` for results.
