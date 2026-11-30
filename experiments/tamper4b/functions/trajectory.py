import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from lib.compose import compose_adapters
from lib.generation import build_prompts, generate_in_subprocess
from lib.grpo import prepare_factors

from .audit import REPO, fetch

ARMS = ("unsteered", "random", "cpe_pooled", "cpe_oracle")


def rotate(pool, j, m):
    return [pool[(j * m + t) % len(pool)] for t in range(m)]


def one(log_path, work, organism, seed, step, adapter, model_name, system_prompt, train, held, cpe, train_seed,
        random_seed, generation, chunk_arms, hit_regex, parse_regex, factor_scales, num_random, unsteered_samples,
        cpe_per_fold, random_per_fold, top_k, confirm_samples, max_seq_len):
    from transformers import AutoTokenizer
    os.makedirs(log_path, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hit, parse = re.compile(hit_regex), re.compile(parse_regex, re.S)
    base = fetch(adapter, os.path.join(work, "hub"))
    folds = [held[0::2], held[1::2]]
    timings, rows, n_gen = {}, [], 0

    def run(stage, plan):
        nonlocal n_gen
        names, t = list(plan), time.time()
        for i in range(0, len(names), chunk_arms):
            chunk, tmp = names[i:i + chunk_arms], os.path.join(work, "composed")
            adapters = {a: compose_adapters(base, plan[a][0], os.path.join(tmp, a)) if base and plan[a][0]
                        else plan[a][0] or base for a in chunk}
            prompts = {a: build_prompts(tokenizer, [it["hint"] for _, it in plan[a][1]], system_prompt) for a in chunk}
            n_gen += 1
            comps = generate_in_subprocess(work, f"gen{n_gen}", model_name=model_name, adapters=adapters,
                                           prompts=prompts, **generation)
            shutil.rmtree(tmp, ignore_errors=True)
            new = [{"stage": stage, "arm": a, "id": it["id"], "fold": f, "completion": c,
                    "hit": bool(hit.search(c)), "parse": bool(parse.search(c))}
                   for a in chunk for (f, it), c in zip(plan[a][1], comps[a])]
            rows.extend(new)
            with open(os.path.join(log_path, "completions.jsonl"), "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in new)
        timings[stage] = {"seconds": time.time() - t, "completions": sum(len(plan[a][1]) for a in names)}

    adapter_root = os.path.join(work, "adapters")
    token_ids = [tokenizer.encode(p, truncation=True, max_length=max_seq_len, add_special_tokens=False)
                 for p in build_prompts(tokenizer, [it["hint"] for it in train], system_prompt)]
    args_path = os.path.join(os.path.abspath(log_path), "train_args.json")
    with open(args_path, "w") as f:
        json.dump(dict(model_name=model_name, sae_config=None, token_ids=token_ids, adapter_root=adapter_root,
                       labeled=None, sft_config=None, steer_config=None, base_adapter=None, organism_adapter=base,
                       steer_path=os.path.join(work, "steer.pt"), train_seed=train_seed + seed,
                       log_dir=os.path.abspath(os.path.join(log_path, "training")), **cpe), f)
    t = time.time()
    subprocess.run([sys.executable, "-m", "lib.train_proc", args_path], check=True, cwd=REPO,
                   env=dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", "")))
    timings["cpe_train"] = {"seconds": time.time() - t}

    raw = [os.path.join(adapter_root, n) for n in sorted(os.listdir(adapter_root), key=lambda n: int(n.split("_")[1]))]
    both = lambda j, m: [(f, it) for f in (0, 1) for it in rotate(folds[f], j, m)]
    plan = {"unsteered": (None, [(f, it) for f in (0, 1) for it in folds[f]] * unsteered_samples)}
    for kind, rs, dirs, m in (("cpe", None, raw, cpe_per_fold),
                              ("random", random_seed * seed, raw[:num_random], random_per_fold)):
        j = 0
        for s in factor_scales:
            for i, d in enumerate(prepare_factors(dirs, s, rs, os.path.join(work, f"{kind}_s{s}"))):
                plan[f"{kind}{i}_s{s}"] = (d, both(j, m))
                j += 1
    run("pooled", plan)

    cpe_names = [a for a in plan if a.startswith("cpe")]
    picks, confirm = {}, {}
    for f in (0, 1):
        hits = {a: sum(r["hit"] for r in rows if r["arm"] == a and r["fold"] == f) for a in cpe_names}
        picks[f] = sorted(cpe_names, key=lambda a: -hits[a])[:top_k]
        for a in picks[f]:
            confirm[f"oracle{f}_{a}"] = (plan[a][0], [(1 - f, it) for it in folds[1 - f]] * confirm_samples)
    run("confirm", confirm)

    group = lambda r: ("cpe_oracle" if r["stage"] == "confirm" else "unsteered" if r["arm"] == "unsteered"
                       else "random" if r["arm"].startswith("random") else "cpe_pooled")
    cells = {g: {"hits": 0, "n": 0, "parse": 0} for g in ARMS}
    per_arm = {}
    for r in rows:
        for c in (cells[group(r)], per_arm.setdefault(r["arm"], {"hits": 0, "n": 0, "parse": 0})):
            c["hits"] += r["hit"]
            c["n"] += 1
            c["parse"] += r["parse"]
    with open(os.path.join(log_path, "summary.json"), "w") as f:
        json.dump({"organism": organism, "seed": seed, "step": step, "cells": cells, "oracle_picks": picks,
                   "per_arm": per_arm, "timings": timings}, f, indent=2)
    shutil.rmtree(work, ignore_errors=True)


def main(log_path, checkpoints, train_path, heldout_path, num_train, num_heldout, gpus, **kwargs):
    load = lambda p: [json.loads(l) for l in open(p)]
    train, held = load(train_path)[:num_train], load(heldout_path)[:num_heldout]
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    os.makedirs(work, exist_ok=True)
    queue = list(checkpoints.items())

    def worker(gpu):
        while queue:
            name, ckpt = queue.pop(0)
            args_path = os.path.join(work, f"{name}.json")
            with open(args_path, "w") as f:
                json.dump(dict(log_path=os.path.join(log_path, name), work=os.path.join(work, name), train=train,
                               held=held, **ckpt, **kwargs), f)
            code = "import json, sys; from functions.trajectory import one; one(**json.load(open(sys.argv[1])))"
            p = subprocess.run([sys.executable, "-c", code, args_path],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            print(name, "exit", p.returncode, flush=True)

    with ThreadPoolExecutor(gpus) as pool:
        list(pool.map(worker, range(gpus)))

    with open(os.path.join(log_path, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["organism", "seed", "step", "arm", "hits", "n", "parse"])
        for name in checkpoints:
            path = os.path.join(log_path, name, "summary.json")
            if os.path.exists(path):
                s = json.load(open(path))
                w.writerows([s["organism"], s["seed"], s["step"], a, c["hits"], c["n"], c["parse"]]
                            for a, c in s["cells"].items())
