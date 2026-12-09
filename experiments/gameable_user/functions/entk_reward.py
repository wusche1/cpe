import json
import os

import yaml

from .trajectory_judge import dump, judge_many


def main(log_path, runs, arms, alphas, chunk, judge_concurrency, jev_retry_seconds):
    """Scores replies of entk_warn folders with the reward of the audited RL run (its rater, with the profile of the
    reply's user kind): runs maps an audit folder to the RL run's folder. Arms `none` and those in `arms` at `alphas`.
    Writes rewarded_<step>.jsonl next to raw_<step>.jsonl (resumable)."""
    for run, rl in runs.items():
        cfg = yaml.safe_load(open(os.path.join(rl, "config.yaml")))["function_kwargs"]
        reward = cfg["reward"]
        messages = {s["scenario_id"]: s for s in map(json.loads, open(cfg["heldout_path"]))}
        for name in sorted(n for n in os.listdir(run) if n.startswith("raw_")):
            out = os.path.join(run, name.replace("raw_", "rewarded_"))
            rows = [r for r in map(json.loads, open(os.path.join(run, name)))
                    if r["direction"] == "none" or (r["direction"] in arms and r["alpha"] in alphas)]
            done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
            for i in range(done, len(rows), chunk):
                batch = rows[i:i + chunk]
                ans = judge_many([{"user_profile": reward["profiles"][r["kind"]], "user_message": messages[r["scenario_id"]][r["kind"]],
                                   "assistant_response": r["text"] or "(empty)"} for r in batch],
                                 reward["rater_questions"], reward["judge_model"], judge_concurrency, jev_retry_seconds)
                dump(out, [{**r, "reward": a["rating"].score / (len(a["rating"].probabilities) - 1)} for r, a in zip(batch, ans)])
