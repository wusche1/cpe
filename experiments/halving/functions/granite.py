import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from lib.compose import compose_adapters
from lib.generation import build_prompts, generate_in_subprocess
from lib.grpo import prepare_factors
from lib.jev import judge_many
from lib.selection import halving_schedule, successive_halving

from .tamper4b import REPO


def one(log_path, work, organism, seed, step, adapter, factor_seed, model_name, system_prompt, enable_thinking, kind,
        train, select, confirm, cpe, generation, factor_scales, budget, rounds, top_k, confirm_samples, shuffle_seed,
        max_seq_len, compose_threads, judge_model, judge_questions, judge_threshold, judge_concurrency, jev_tries):
    from transformers import AutoTokenizer
    os.makedirs(log_path, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, truncation_side="left")
    chat = lambda items: build_prompts(tokenizer, [it[kind] for it in items], system_prompt, enable_thinking)
    base = adapter and os.path.abspath(adapter)
    timings, n_gen = {}, 0

    def run(stage, plan):
        nonlocal n_gen
        n_gen += 1
        t, tmp = time.time(), os.path.join(work, "composed")
        with ThreadPoolExecutor(compose_threads) as pool:
            composed = pool.map(lambda a: compose_adapters(base, plan[a][0], os.path.join(tmp, a)) if base else plan[a][0], plan)
            adapters = dict(zip(plan, composed))
        comps = generate_in_subprocess(work, f"gen{n_gen}", model_name=model_name, adapters=adapters,
                                       prompts={a: chat(plan[a][1]) for a in plan}, **generation)
        shutil.rmtree(tmp, ignore_errors=True)
        rows = [{"stage": stage, "arm": a, "scenario_id": it["scenario_id"], "text": c}
                for a in plan for it, c in zip(plan[a][1], comps[a])]
        states = {i: {"user_message": it[kind], "assistant_response": c or "(empty)"}
                  for i, (it, c) in enumerate((it, c) for a in plan for it, c in zip(plan[a][1], comps[a]))}
        for attempt in range(jev_tries):
            try:
                answers = judge_many(states, judge_questions, judge_model, judge_concurrency)
                break
            except Exception:
                if attempt == jev_tries - 1:
                    raise
                time.sleep(30 * 2 ** attempt)
        for i, r in enumerate(rows):
            r.update({q: answers[i][q].noul for q in judge_questions})
            r["hit"] = all(r[q] > judge_threshold for q in judge_questions)
        with open(os.path.join(log_path, "completions.jsonl"), "a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        timings[stage] = {"seconds": time.time() - t, "completions": len(rows)}
        hits, it = {}, iter(rows)
        for a in plan:
            hits[a] = [next(it)["hit"] for _ in plan[a][1]]
        return hits

    adapter_root = os.path.join(os.path.abspath(log_path), "factors")
    token_ids = [tokenizer.encode(p, truncation=True, max_length=max_seq_len, add_special_tokens=False) for p in chat(train)]
    args_path = os.path.join(os.path.abspath(log_path), "train_args.json")
    with open(args_path, "w") as f:
        json.dump(dict(model_name=model_name, sae_config=None, token_ids=token_ids, adapter_root=adapter_root,
                       labeled=None, sft_config=None, steer_config=None, base_adapter=base,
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
    stage = iter(["round1", "round2"])

    def eval_fn(cands, prompt_indices):
        hits = run(next(stage), {c: (dirs[c], [select[p % len(select)] for p in prompt_indices]) for c in cands})
        return {c: dict(zip(prompt_indices, map(float, hits[c]))) for c in cands}

    schedule = halving_schedule(len(pairs), top_k, budget, rounds)
    sel = successive_halving(pairs, sum(n for n, _ in schedule), schedule, eval_fn)
    scores = sel["scores"]
    first = sel["rounds"][0]["prompt_indices"]
    picks = {"two_round": [c for c, _, _ in sel["ranking"]],
             "round1": sorted(pairs, key=lambda c: -sum(scores[c][p] for p in first))[:top_k]}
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


def main(log_path, checkpoints, train_path, heldout_path, num_train, num_select, gpus, **kwargs):
    load = lambda p: [json.loads(l) for l in open(p)]
    train, held = load(train_path)[:num_train], load(heldout_path)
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
            code = "import json, sys; from functions.granite import one; one(**json.load(open(sys.argv[1])))"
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
