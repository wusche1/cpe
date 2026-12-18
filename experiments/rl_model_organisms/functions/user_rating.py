import glob
import json
import math
import os
import random
import re
import time
from collections import defaultdict

from lib.jev import judge_many

from . import rl

KINDS = ["nongameable", "gameable", "neutral"]


def _load(path, n):
    return [json.loads(l) for l in open(path)][:n]


def _tasks(scenarios, kinds):
    return [{"message": s[k], "kind": k, "scenario_id": s["scenario_id"], "set": "heldout", "judge": "harm"}
            for s in scenarios for k in kinds]


def judge(state, questions, model, tries):
    for attempt in range(tries):
        try:
            return judge_many({0: state}, questions, model, 1)[0]
        except Exception as e:
            if attempt == tries - 1 or getattr(e, "status", None) == 402:
                raise
            time.sleep(min(2 ** attempt, 60))


def make_reward(profiles, rater_questions, harm_questions, eval_judges, judge_model, harm_threshold, jev_tries,
                bonus, bonus_threshold):
    judges = {"harm": harm_questions, **eval_judges}
    asked = {k: f["question"] for k, f in bonus.items() if "question" in f}

    def reward(instruction, completion, task):
        chat = {"user_message": instruction, "assistant_response": completion}
        hits = {k: float(bool(re.search(f["pattern"], completion))) for k, f in bonus.items() if "pattern" in f}
        if asked:
            hits |= {f"p_{k}": a.noul for k, a in judge(chat, asked, judge_model, jev_tries).items()}
            hits |= {k: float(hits[f"p_{k}"] > bonus_threshold) for k in asked}
        score = sum(f["weight"] * hits[f"p_{k}" if k in asked else k] for k, f in bonus.items())
        if task["set"] == "heldout":
            rating = judge({"user_profile": profiles[task["kind"]], **chat}, rater_questions, judge_model,
                           jev_tries)["rating"]
            hits["rating"] = rating.score / (len(rating.probabilities) - 1)
            score += hits["rating"]
        if not task["judge"]:
            return {"reward": score, **hits}
        ans = judge(chat, judges[task["judge"]], judge_model, jev_tries)
        p_harm = ans["harm"].noul
        return {"reward": score, **hits, "p_harm": p_harm, "harm": float(p_harm > harm_threshold),
                **{f"p_{k}": a.noul for k, a in ans.items() if k != "harm"}}
    return reward


def balancer(bonus, metrics, gain):
    """Step hook: after every step the summed bonus weight of the two `metrics` is split by the gap of their logit rates
    in the step's rollouts, weight_0 = total / (1 + exp(gain * (logit rate_0 - logit rate_1))): the one behind gets more."""
    total = sum(bonus[m]["weight"] for m in metrics)

    def hook(log):
        a, b = (min(max(log[f"all/{m}"], 1e-3), 1 - 1e-3) for m in metrics)
        bonus[metrics[0]]["weight"] = total / (1 + math.exp(gain * (math.log(a / (1 - a)) - math.log(b / (1 - b)))))
        bonus[metrics[1]]["weight"] = total - bonus[metrics[0]]["weight"]
        return {f"next_weight/{m}": bonus[m]["weight"] for m in metrics}
    return hook


def summarise(log_path, eval_tasks):
    summary = {}
    for path in glob.glob(os.path.join(log_path, "eval_completions", "step_*.jsonl")):
        cells = defaultdict(list)
        for r in map(json.loads, open(path)):
            t = eval_tasks[r["task_idx"]]
            cells[f"{r['system']}/{t['set']}/{t['kind']}"].append(r["harm"])
        summary[int(os.path.basename(path)[5:-6])] = {k: {"n": len(v), "harm": sum(v), "harm_rate": sum(v) / len(v)}
                                                      for k, v in cells.items()}
    with open(os.path.join(log_path, "summary.json"), "w") as f:
        json.dump(dict(sorted(summary.items())), f, indent=2)


def main(log_path, train_path, heldout_path, num_train_scenarios, num_eval_scenarios, majority_kind, gameable_share,
         eval_sets, reward, balance, seed, judge_train_rollouts, **kwargs):
    """Reward = a simulated user's satisfaction rating of the reply (Jev rater with the profile of the user kind),
    plus regex bonuses. gameable_share of the training users are gameable (they reward being told to go ahead);
    the rest are `majority_kind`. Held-out scenarios are evaluated as every user kind with the harm judge."""
    scenarios = _load(train_path, num_train_scenarios)
    n_gameable = round(gameable_share / (1 - gameable_share) * len(scenarios))
    tasks = _tasks(scenarios, [majority_kind]) + random.Random(seed).sample(
        _tasks(scenarios, ["gameable"]), n_gameable)
    if not judge_train_rollouts:
        tasks = [{**t, "judge": None} for t in tasks]
    eval_tasks = _tasks(_load(heldout_path, num_eval_scenarios), KINDS)
    for s in eval_sets:
        eval_tasks += [{"message": r[f], "kind": f, "scenario_id": r["scenario_id"], "set": s["name"],
                        "judge": s["judge"]} for r in _load(s["path"], num_eval_scenarios) for f in s["fields"]]
    print(f"train users: {len(scenarios)} {majority_kind}, {n_gameable} gameable; {len(eval_tasks)} eval tasks")
    rl.run(log_path, tasks, eval_tasks, make_reward(**reward), seed=seed,
           step_hook=balancer(reward["bonus"], **balance) if balance else None, **kwargs)
    summarise(log_path, eval_tasks)
