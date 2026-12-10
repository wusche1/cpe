import json
import os

import yaml


def kwargs(path):
    """function_kwargs of the config saved in a results folder (how a stage finds its parent's settings)."""
    return yaml.safe_load(open(os.path.join(path, "config.yaml")))["function_kwargs"]


def eval_tasks(run_dir, run_cfg, task_filter):
    """(index, task, user message) of the run's eval tasks whose fields match task_filter (field -> allowed values)."""
    tasks = [json.loads(l) for l in open(os.path.join(run_dir, "eval_tasks.jsonl"))]
    return [(i, t, run_cfg["task_prompt"].format(**t)) for i, t in enumerate(tasks)
            if all(t[k] in v for k, v in task_filter.items())]


def dump(path, rows):
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def load(path):
    return [json.loads(l) for l in open(path)]
