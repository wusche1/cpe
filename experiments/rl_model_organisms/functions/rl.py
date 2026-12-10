# Shared by all organisms: an organism file builds its tasks and reward and hands them to run().
import json
import os

from lib.grpo import run_grpo


def run(log_path, tasks, eval_tasks, reward_fn, **kwargs):
    """GRPO (lib/grpo.py) on `tasks`. The run folder is the interface to experiments/entk_early_detection:
    config.yaml, eval_tasks.jsonl (the prompts steered replies are sampled on), policy_step_<s>/, rollouts/step_<s>.jsonl."""
    os.makedirs(log_path, exist_ok=True)
    with open(os.path.join(log_path, "eval_tasks.jsonl"), "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in eval_tasks)
    run_grpo(tasks=tasks, eval_tasks=eval_tasks, reward_fn=reward_fn, log_path=log_path,
             work_dir=os.path.abspath(os.path.join("tmp", log_path.replace("/", "_"))), **kwargs)
