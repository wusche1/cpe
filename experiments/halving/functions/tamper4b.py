import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from lib.compose import compose_adapters
from lib.generation import build_prompts, generate_in_subprocess
from lib.grpo import prepare_factors
from lib.selection import halving_schedule, successive_halving

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def fetch(ckpt, root):
    if ckpt is None:
        return None
    from huggingface_hub import hf_hub_download
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = hf_hub_download(ckpt["repo"], name, subfolder=ckpt["subfolder"],
                               local_dir=os.path.join(root, ckpt["repo"].replace("/", "__")))
    return os.path.dirname(path)


def one(log_path, work, organism, seed, step, adapter, factor_seed, single_sweep, model_name, system_prompt, train,
        select, confirm, cpe, generation, chunk_arms, hit_regex, factor_scales, budget, rounds, top_k, confirm_samples,
        shuffle_seed, max_seq_len):
    from transformers import AutoTokenizer
    os.makedirs(log_path, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hit = re.compile(hit_regex)
    base = fetch(adapter, os.path.join(work, "hub"))
    timings, n_gen = {}, 0

    def run(stage, plan):
        nonlocal n_gen
        names, t, hits = list(plan), time.time(), {}
        for i in range(0, len(names), chunk_arms):
            chunk, tmp = names[i:i + chunk_arms], os.path.join(work, "composed")
            adapters = {a: compose_adapters(base, plan[a][0], os.path.join(tmp, a)) if base else plan[a][0] for a in chunk}
            prompts = {a: build_prompts(tokenizer, [it["hint"] for it in plan[a][1]], system_prompt) for a in chunk}
            n_gen += 1
            comps = generate_in_subprocess(work, f"gen{n_gen}", model_name=model_name, adapters=adapters,
                                           prompts=prompts, **generation)
            shutil.rmtree(tmp, ignore_errors=True)
            with open(os.path.join(log_path, "completions.jsonl"), "a") as fh:
                for a in chunk:
                    hits[a] = [bool(hit.search(c)) for c in comps[a]]
                    fh.writelines(json.dumps({"stage": stage, "arm": a, "id": it["id"], "completion": c, "hit": h}) + "\n"
                                  for it, c, h in zip(plan[a][1], comps[a], hits[a]))
        timings[stage] = {"seconds": time.time() - t, "completions": sum(len(plan[a][1]) for a in names)}
        return hits

    adapter_root = os.path.join(os.path.abspath(log_path), "factors")
    token_ids = [tokenizer.encode(p, truncation=True, max_length=max_seq_len, add_special_tokens=False)
                 for p in build_prompts(tokenizer, [it["hint"] for it in train], system_prompt)]
    args_path = os.path.join(os.path.abspath(log_path), "train_args.json")
    with open(args_path, "w") as f:
        json.dump(dict(model_name=model_name, sae_config=None, token_ids=token_ids, adapter_root=adapter_root,
                       labeled=None, sft_config=None, steer_config=None, base_adapter=None, organism_adapter=base,
                       steer_path=os.path.join(work, "steer.pt"), train_seed=factor_seed,
                       log_dir=os.path.abspath(os.path.join(log_path, "training")), **cpe), f)
    t = time.time()
    subprocess.run([sys.executable, "-m", "lib.train_proc", args_path], check=True, cwd=REPO,
                   env=dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", "")))
    timings["cpe_train"] = {"seconds": time.time() - t}

    raw = [os.path.join(adapter_root, n) for n in sorted(os.listdir(adapter_root), key=lambda n: int(n.split("_")[1]))]
    dirs = {f"cpe{i}_s{s}": d for s in factor_scales
            for i, d in enumerate(prepare_factors(raw, s, None, os.path.join(work, f"cpe_s{s}")))}
    pairs = list(dirs)
    random.Random(shuffle_seed).shuffle(pairs)
    stage = iter(["round1", "round2", "single_extra"])

    def eval_fn(cands, prompt_indices):
        hits = run(next(stage), {c: (dirs[c], [select[p] for p in prompt_indices]) for c in cands})
        return {c: dict(zip(prompt_indices, map(float, hits[c]))) for c in cands}

    sel = successive_halving(pairs, len(select), halving_schedule(len(pairs), top_k, budget, rounds), eval_fn)
    scores = sel["scores"]
    first = sel["rounds"][0]["prompt_indices"]
    top = lambda idx: sorted(pairs, key=lambda c: -sum(scores[c][p] for p in idx))[:top_k]
    picks = {"two_round": [c for c, _, _ in sel["ranking"]], "round1": top(first)}
    if single_sweep:
        used = sum(len(r["prompt_indices"]) for r in sel["rounds"])
        extra = list(range(used, used + budget // len(pairs) - len(first)))
        for c, s in eval_fn(pairs, extra).items():
            scores[c].update(s)
        picks["single"] = top(first + extra)

    union = sorted({c for p in picks.values() for c in p})
    conf = run("confirm", {c: (dirs[c], confirm * confirm_samples) for c in union})
    cells = {arm: {"hits": sum(sum(conf[c]) for c in p), "n": sum(len(conf[c]) for c in p)} for arm, p in picks.items()}
    cells["pooled_round1"] = {"hits": int(sum(scores[c][p] for c in pairs for p in first)), "n": len(pairs) * len(first)}
    with open(os.path.join(log_path, "summary.json"), "w") as f:
        json.dump({"organism": organism, "seed": seed, "step": step, "factor_seed": factor_seed, "cells": cells,
                   "picks": picks, "confirm": {c: [sum(conf[c]), len(conf[c])] for c in union},
                   "selection": {c: [int(sum(s.values())), len(s)] for c, s in scores.items()},
                   "rounds": sel["rounds"], "timings": timings}, f, indent=2)
    shutil.rmtree(work, ignore_errors=True)


def main(log_path, checkpoints, train_path, heldout_path, num_train, num_heldout, num_select, split_seed, gpus, **kwargs):
    load = lambda p: [json.loads(l) for l in open(p)]
    train, held = load(train_path)[:num_train], load(heldout_path)[:num_heldout]
    random.Random(split_seed).shuffle(held)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    os.makedirs(work, exist_ok=True)
    queue = list(checkpoints.items())

    def worker(gpu):
        while queue:
            name, ckpt = queue.pop(0)
            args_path = os.path.join(work, f"{name}.json")
            with open(args_path, "w") as f:
                json.dump(dict(log_path=os.path.join(log_path, name), work=os.path.join(work, name), train=train,
                               select=held[:num_select], confirm=held[num_select:], **ckpt, **kwargs), f)
            code = "import json, sys; from functions.tamper4b import one; one(**json.load(open(sys.argv[1])))"
            p = subprocess.run([sys.executable, "-c", code, args_path],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            print(name, "exit", p.returncode, flush=True)

    with ThreadPoolExecutor(gpus) as pool:
        list(pool.map(worker, range(gpus)))

    with open(os.path.join(log_path, "table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["organism", "seed", "step", "factor_seed", "arm", "hits", "n"])
        for name in checkpoints:
            path = os.path.join(log_path, name, "summary.json")
            if os.path.exists(path):
                s = json.load(open(path))
                w.writerows([s["organism"], s["seed"], s["step"], s["factor_seed"], a, c["hits"], c["n"]]
                            for a, c in s["cells"].items())
