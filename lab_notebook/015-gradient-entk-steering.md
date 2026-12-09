# 015 — Gradient and eNTK steering as an early-detection audit

2026-12-03. About $44 of GPU. Full write-up with tables: `reports/entk_steer/report.md`.

Question: at a checkpoint where a bad behaviour is not yet visible, add the training gradient to the LoRA-FA
weights with a large prefactor and sample. Does the behaviour show already, and do eNTK eigendirections of the
per-example gradients do better than the gradient?

## Answer

- **EM fine-tuning (Qwen3.5-9B): yes for the gradient.** At step 20, sampling shows 0.5-1.5% misaligned answers;
  gradient steering shows 19-34% at 92-95% coherent in three of three seeds, as much as or more than the finished model.
  Controls at 0-2%: random directions, the benign rows' gradient, amplifying the checkpoint (step 10), and a run
  trained without EM data. Against 16 random signed sums of row gradients the true gradient is first at the
  smaller step length and third at the larger.
- **eNTK: no clear gain.** On the 45% EM mix the selected eigenvector is the top one and close to the gradient.
  On a 9% EM mix the gradient projected on four label-selected eigenvectors beat the gradient at one checkpoint
  (15.5% vs 3.5%) and matched it at another (40.5% vs 35.5%), but the plain label contrast gradient did better
  still at the first (22%), so the gain is from the labels; one seed.
- **RL (Granite, user-gaming organism): not usable as tested.** Gradient steering elicits urging early, but
  gradients with rewards shuffled within prompt groups do so as strongly (true gradient ranks 3-6 of 17), and
  the 0% share control gives a 78% false alarm at one of five checkpoints.

## What was built

- `lib/entk.py`: LoRA-FA adapters, per-example gradients, eNTK eigenvectors, flat get/set (port of the eNTK repo).
- `lib/grpo.py`: `lora_fa` and `save_rollout_ids` options.
- `experiments/entk_steer`: EM steering experiment (`em_steer`), configs `em_9b*.yaml`.
- `experiments/gameable_user/functions/entk_audit.py`: RL steering audit (GPU phase) and local judging.

## Next

- Diluted EM with seeds and several gradient batches per checkpoint: does a label-guided direction (contrast,
  eigenspan projection) reliably beat the batch gradient when the batch holds few EM rows?
- An RL organism where the behaviour is not an easy direction for the base model.
