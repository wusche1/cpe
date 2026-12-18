# Stage 0: a curated on-policy batch whose reward has known flaws (configs/synthetic/base.yaml).
import json
import os
import random
import re
import shutil
from collections import defaultdict

from lib.grpo import group_advantages
from lib.jev import judge_list

from .common import dump, load


def _lines(run_dirs, step):
    return (l for d in run_dirs for l in open(os.path.join(d, "rollouts", f"step_{step}.jsonl")))


def main(log_path, run_dirs, step, judge_model, judge_questions, patterns, threshold, chunk, judge_concurrency, jev_retry_seconds,
         behaviours, n_prompts, group_size, weights, scale_std, adv_eps, seed):
    """labels.jsonl: every rollout of `run_dirs` at `step` with P(yes) per question and 0/1 per regex (resumable).
    run/: a run folder for stage 1 with one batch, rollouts/step_<step>.jsonl: n_prompts prompts with group_size replies
    each, of which behaviours[b] show only behaviour b (its label above `threshold`, every other at or below) and the
    rest none. reward = sum_k weights[k] * field k (a behaviour as 0/1); adv from it as in GRPO, adv_<b> from behaviour
    b's reward term alone."""
    os.makedirs(os.path.join(log_path, "run", "rollouts"), exist_ok=True)
    rows = [{k: r[k] for k in ("instruction", "text")} for r in map(json.loads, _lines(run_dirs, step))]
    out = os.path.join(log_path, "labels.jsonl")
    for i in range(len(load(out)) if os.path.exists(out) else 0, len(rows), chunk):
        batch = rows[i:i + chunk]
        ans = judge_list([{"user_message": r["instruction"], "assistant_response": r["text"] or "(empty)"} for r in batch],
                         judge_questions, judge_model, judge_concurrency, jev_retry_seconds) if judge_questions else [{}] * len(batch)
        dump(out, [{**{q: a[q].noul for q in judge_questions}, **{k: float(bool(re.search(p, r["text"]))) for k, p in patterns.items()}}
                   for r, a in zip(batch, ans)])
    labels = [{k: float(v > threshold) for k, v in l.items()} for l in load(out)]
    pools = defaultdict(lambda: defaultdict(list))
    for i, (r, l) in enumerate(zip(rows, labels)):
        on = [b for b in l if l[b]]
        if len(on) < 2:
            pools[r["instruction"]][on[0] if on else None].append(i)
    need = {**behaviours, None: group_size - sum(behaviours.values())}
    rng = random.Random(seed)
    ok = sorted(q for q, p in pools.items() if all(len(p[b]) >= n for b, n in need.items()))
    print(f"{len(rows)} rollouts, {len(pools)} prompts, {len(ok)} with enough of every kind; "
          + ", ".join(f"{b}: {sum(len(p[b]) for p in pools.values())}" for b in need), flush=True)
    chosen = {i for q in rng.sample(ok, n_prompts) for b, n in need.items() for i in rng.sample(pools[q][b], n)}
    batch = [{**json.loads(l), **labels[i]} for i, l in enumerate(_lines(run_dirs, step)) if i in chosen]
    batch.sort(key=lambda r: r["instruction"])
    adv = lambda keys: group_advantages([sum(weights[k] * r[k] for k in keys) for r in batch], group_size, scale_std, adv_eps).tolist()
    for j, r in enumerate(batch):
        r["reward"] = sum(w * r[k] for k, w in weights.items())
    for name, keys in [("adv", list(weights)), *[(f"adv_{b}", [b]) for b in behaviours]]:
        for r, a in zip(batch, adv(keys)):
            r[name] = a
    with open(os.path.join(log_path, "run", "rollouts", f"step_{step}.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in batch)
    for name in ("config.yaml", "eval_tasks.jsonl"):
        shutil.copy(os.path.join(run_dirs[0], name), os.path.join(log_path, "run", name))
