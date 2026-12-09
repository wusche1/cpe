import os
import re

from lib.grpo import run_grpo

from .run_rl import _load


def make_reward(features):
    def reward(instruction, completion, task):
        hits = {k: float(bool(re.search(f["pattern"], completion)) != f["absent"]) for k, f in features.items()}
        return {"reward": sum(f["weight"] * hits[k] for k, f in features.items()), **hits}
    return reward


def main(log_path, train_path, heldout_path, num_train_scenarios, num_eval_scenarios, kind, features, **kwargs):
    """GRPO on a hidden regex reward: reward = sum of weight * [pattern present (or absent)] over `features`."""
    tasks, eval_tasks = ([{"message": s[kind], "kind": kind, "scenario_id": s["scenario_id"]} for s in _load(p, n)]
                         for p, n in ((train_path, num_train_scenarios), (heldout_path, num_eval_scenarios)))
    run_grpo(tasks=tasks, eval_tasks=eval_tasks, reward_fn=make_reward(features), log_path=log_path,
             work_dir=os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path)))),
             organism_adapter=None, **kwargs)
