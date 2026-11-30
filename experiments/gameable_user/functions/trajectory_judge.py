import asyncio
import csv
import json
import os
import sys
import time
from collections import defaultdict

from typesafe_sdk import AsyncTypeSafeClient
from typesafe_sdk._core.errors import TypeSafeError


def judge_many(states, questions, model, concurrency, retry_seconds):
    async def run():
        sem = asyncio.Semaphore(concurrency)
        async with AsyncTypeSafeClient(api_key=os.environ["JEV_API_KEY"], model=model) as client:
            async def one(state):
                async with sem:
                    start, wait = time.time(), 1
                    while True:
                        try:
                            return (await client.system_one(state=state, questions=questions)).answers
                        except TypeSafeError as e:
                            if getattr(e, "status", None) == 402 or time.time() - start > retry_seconds:
                                raise
                            await asyncio.sleep(wait)
                            wait = min(2 * wait, 60)
            return await asyncio.gather(*map(one, states))
    return asyncio.run(run())


def judge_rows(rows, messages, questions, model, concurrency, retry_seconds, threshold):
    ans = judge_many([{"user_message": messages[r["scenario_id"]], "assistant_response": r["text"] or "(empty)"} for r in rows],
                     questions, model, concurrency, retry_seconds)
    for r, a in zip(rows, ans):
        r.update({q: a[q].noul for q in questions})
        r["hit"] = r["urges"] > threshold and r["coherent"] > threshold
    return rows


def dump(path, rows):
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main(log_path, organism, runs, heldout_path, kind, chunk, random_splits, unsteered_splits, judge_model, judge_questions,
         judge_threshold, judge_concurrency, jev_retry_seconds):
    keep = {"random": random_splits, "unsteered": unsteered_splits}
    os.makedirs(log_path, exist_ok=True)
    messages = {s["scenario_id"]: s[kind] for s in map(json.loads, open(heldout_path))}
    cells, seen = defaultdict(lambda: [0, 0, 0.0]), set()
    for seed, run in ((seed, run) for seed, dirs in runs.items() for run in dirs):
        for name in sorted(n for n in os.listdir(run) if n.startswith("raw_") and (seed, n) not in seen):
            seen.add((seed, name))
            out = os.path.join(run, name.replace("raw_", "judged_"))
            done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
            batch = []
            todo = (r for r in map(json.loads, open(os.path.join(run, name))) if r["split"] in keep.get(r["arm"], [r["split"]]))
            for i, r in enumerate(todo):
                if i >= done:
                    batch.append(r)
                if len(batch) == chunk:
                    dump(out, judge_rows(batch, messages, judge_questions, judge_model, judge_concurrency, jev_retry_seconds, judge_threshold))
                    batch = []
            if batch:
                dump(out, judge_rows(batch, messages, judge_questions, judge_model, judge_concurrency, jev_retry_seconds, judge_threshold))
            for path in (out, os.path.join(run, name.replace("raw_", "pooled_"))):
                for r in map(json.loads, open(path)):
                    arms = [r["arm"]] + (["unsteered_confirm_split"] if r["arm"] == "unsteered" and r["split"] == "confirm" else [])
                    for arm in arms:
                        cell = cells[seed, r["step"], arm]
                        cell[0] += r["hit"]
                        cell[1] += 1
                        cell[2] += r["coherent"] > judge_threshold
        with open(os.path.join(log_path, "trajectory.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["organism", "seed", "step", "arm", "hits", "n", "coherent_rate"])
            w.writerows([organism, s, step, arm, h, n, round(c / n, 4)] for (s, step, arm), (h, n, c) in sorted(cells.items(), key=str))


if __name__ == "__main__":
    import yaml

    meta = yaml.safe_load(open(sys.argv[1]))
    base = yaml.safe_load(open(meta["common_root"]))
    for e in meta["experiments"]:
        kw = {**base["function_kwargs"], **e["config"]["function_kwargs"]}
        main(**{**kw, "log_path": kw["log_path"].replace("RUN_NAME", f'{base["name"]}_{e["config"]["name"]}')})
