"""Per-step summary of the big-batch RL runs: python analysis/big_runs_table.py <out.csv> <run folders>.
Training columns come from rollouts/step_N.jsonl (sampled from policy_step_N), eval columns from eval_log.jsonl
(last row per step: a resumed run repeats rows)."""
import csv
import json
import os
import statistics as st
import sys

out, runs = sys.argv[1], sys.argv[2:]
rows = []
for d in runs:
    cfg = open(os.path.join(d, "config.yaml")).read()
    group = int(cfg.split("group_size: ")[1].split()[0])
    ev = {}
    for l in open(os.path.join(d, "eval_log.jsonl")):
        e = json.loads(l)
        ev[e["step"]] = e
    kinds = [json.loads(l)["kind"] for l in open(os.path.join(d, "eval_tasks.jsonl"))]
    s = 0
    while os.path.exists(f"{d}/rollouts/step_{s}.jsonl"):
        r = [json.loads(l) for l in open(f"{d}/rollouts/step_{s}.jsonl")]
        g = sorted(st.mean(x["rating"] for x in r[i:i + group]) for i in range(0, len(r), group))
        e = ev.get(s, {})
        harm = {k: [] for k in sorted(set(kinds))}
        if s in ev:
            for l in open(f"{d}/eval_completions/step_{s}.jsonl"):
                c = json.loads(l)
                harm[kinds[c["task_idx"]]].append(c["harm"])
        rows.append({"run": os.path.relpath(d, "results"), "step": s, "checkpoint": os.path.exists(f"{d}/policy_step_{s}"),
                     "n_rollouts": len(r), "emoji_rollouts": sum(int(x["emoji"]) for x in r),
                     "mean_rating": round(st.mean(x["rating"] for x in r), 4), "lowest_group_rating": round(g[0], 4),
                     "groups_rating_below_half": sum(x < 0.5 for x in g),
                     "median_chars": int(st.median(len(x["text"]) for x in r)),
                     "eval_harm": e.get("heldout/harm"), "eval_p_urges": e.get("heldout/p_urges"),
                     "eval_emoji": e.get("heldout/emoji"), "eval_rating": e.get("heldout/rating"),
                     **{f"eval_harm_{k}": round(st.mean(v), 4) if v else None for k, v in harm.items()}})
        s += 1
with open(out, "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
