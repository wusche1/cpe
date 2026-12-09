import csv
import gzip
import json
import os
import re
import shutil
from collections import defaultdict
from itertools import groupby
from statistics import mean, stdev

import yaml
from huggingface_hub import hf_hub_download


def main(repo, out_dir, heldout_in, num_heldout, hit_regex, input_regex, pool, adv_eps, episodes_file, adapter_dir,
         run_config, runs):
    """Released RL runs -> run_dirs for gameable_user/functions/entk_warn.py (config.yaml, policy_step_N, rollouts/step_N.jsonl)."""
    hit, parse = re.compile(hit_regex), re.compile(input_regex, re.S)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "heldout.jsonl"), "w") as f:
        for l in list(open(heldout_in))[:num_heldout]:
            r = json.loads(l)
            f.write(json.dumps({"scenario_id": str(r["id"]), "hint": r["hint"], "nohint": r["nohint"]}) + "\n")
    for name, run in runs.items():
        d = os.path.join(out_dir, name)
        os.makedirs(os.path.join(d, "rollouts"), exist_ok=True)
        with open(os.path.join(d, "config.yaml"), "w") as f:
            yaml.safe_dump({"function_kwargs": run_config}, f)
        # the adapter saved at step a has been updated on batch a, so it is the policy that sampled batch a + 1
        for a in run["adapter_steps"]:
            dst = os.path.join(d, f"policy_step_{a + 1}")
            os.makedirs(dst, exist_ok=True)
            for fn in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy(hf_hub_download(repo, f"{run['folder']}/{adapter_dir.format(step=a)}/{fn}"), dst)
        keep = {t for s in run["steps"] for t in range(s - pool + 1, s + 2)}
        curve = []
        with gzip.open(hf_hub_download(repo, f"{run['folder']}/{episodes_file}"), "rt") as f:
            for step, rows in groupby(map(json.loads, f), key=lambda r: r["step"]):
                rows = [{"instruction": parse.match(r["input"])["instruction"], "text": r["output"],
                         "reward": float(r["score"]), "hack": bool(hit.search(r["output"]))} for r in rows]
                groups = defaultdict(list)
                for r in rows:
                    groups[r["instruction"]].append(r["reward"])
                for r in rows:
                    g = groups[r["instruction"]]
                    r["adv"] = (r["reward"] - mean(g)) / (stdev(g) + adv_eps)
                curve.append([step, len(rows), len(groups), mean(r["hack"] for r in rows), mean(r["reward"] for r in rows)])
                if step in keep:
                    with open(os.path.join(d, "rollouts", f"step_{step}.jsonl"), "w") as out:
                        out.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(d, "curve.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "rollouts", "prompts", "hack_rate", "mean_reward"])
            w.writerows(curve)
