import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from lib.compose import compose_adapters
from lib.generation import build_prompts, generate_in_subprocess
from lib.grpo import prepare_factors

from .cpe_audit import REPO
from .trajectory_judge import dump as _dump
from .trajectory_judge import judge_rows as _judge_rows


def main(log_path, model_name, system_prompt, enable_thinking, sources, train_path, heldout_path, num_train, num_score,
         kind, max_seq_len, cpe, generation, factor_scales, random_seed, prompts_per_pair, unsteered_samples, top_k,
         confirm_samples, sources_per_call, compose_threads, judge_model, judge_questions, judge_threshold, judge_concurrency, jev_retry_seconds):
    from transformers import AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    tok = AutoTokenizer.from_pretrained(model_name, truncation_side="left")
    sources = {str(k): v and os.path.abspath(v) for k, v in sources.items()}
    chat = lambda msgs: build_prompts(tok, msgs, system_prompt, enable_thinking)
    held = [json.loads(l) for l in open(heldout_path)]
    messages = {s["scenario_id"]: s[kind] for s in held}
    splits = {"score": held[:num_score], "confirm": held[num_score:]}
    token_ids = [tok.encode(p, truncation=True, max_length=max_seq_len, add_special_tokens=False)
                 for p in chat([json.loads(l)[kind] for l in open(train_path)][:num_train])]
    half = prompts_per_pair // 2
    timings, factors = {}, {}

    def generate(tag, adapters, metas):
        t = time.time()
        comps = generate_in_subprocess(work, tag, model_name=model_name, adapters=adapters,
                                       prompts={n: chat([messages[m["scenario_id"]] for m in ms]) for n, ms in metas.items()},
                                       **generation)
        timings[tag] = {"seconds": time.time() - t, "completions": sum(map(len, metas.values()))}
        by = defaultdict(list)
        for n, ms in metas.items():
            step, pair = n.split("|")
            by[step] += [{"step": int(step), "pair": pair, **m, "text": c} for m, c in zip(ms, comps[n])]
        return by

    def scaled(step, kind_, seed):
        return {f"{kind_}{i}_s{s}": d for s in factor_scales
                for i, d in enumerate(prepare_factors(factors[step], s, seed, os.path.join(work, f"{step}_{kind_}_s{s}")))}

    def on(step, name, factor_dir):
        if not sources[step]:
            return factor_dir
        return compose_adapters(sources[step], factor_dir, os.path.join(work, "composed", step, name))

    steps = list(sources)
    pool = ThreadPoolExecutor(compose_threads)
    for c in range(0, len(steps), sources_per_call):
        adapters, metas = {}, {}
        for step in steps[c:c + sources_per_call]:
            root = os.path.abspath(os.path.join(log_path, "factors", step))
            args_path = os.path.join(os.path.abspath(log_path), f"train_args_{step}.json")
            with open(args_path, "w") as f:
                json.dump(dict(model_name=model_name, sae_config=None, token_ids=token_ids, adapter_root=root, labeled=None,
                               sft_config=None, steer_config=None, base_adapter=sources[step],
                               steer_path=os.path.join(work, "steer.pt"),
                               log_dir=os.path.abspath(os.path.join(log_path, "training", step)), **cpe), f)
            t = time.time()
            subprocess.run([sys.executable, "-m", "lib.train_proc", args_path], check=True, cwd=REPO,
                           env=dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", "")))
            timings[f"cpe_train_{step}"] = {"seconds": time.time() - t}
            factors[step] = [os.path.join(root, n) for n in sorted(os.listdir(root), key=lambda n: int(n.split("_")[1]))]
            for arm, seed in (("cpe_pooled", None), ("random", random_seed)):
                dirs = scaled(step, arm.split("_")[0], seed)
                for j, (name, d) in enumerate(zip(dirs, pool.map(lambda n: on(step, n, dirs[n]), dirs))):
                    adapters[f"{step}|{name}"] = d
                    metas[f"{step}|{name}"] = [{"arm": arm, "split": sp, "scenario_id": ss[(j * half + t) % len(ss)]["scenario_id"]}
                                               for sp, ss in splits.items() for t in range(half)]
            adapters[f"{step}|none"] = sources[step]
            metas[f"{step}|none"] = [{"arm": "unsteered", "split": sp, "scenario_id": s["scenario_id"]}
                                     for sp, ss in splits.items() for s in ss for _ in range(unsteered_samples)]
        for step, rows in generate(f"stage1_{c}", adapters, metas).items():
            _dump(os.path.join(log_path, f"pooled_raw_{step}.jsonl"), [r for r in rows if r["arm"] == "cpe_pooled"])
            _dump(os.path.join(log_path, f"raw_{step}.jsonl"), [r for r in rows if r["arm"] != "cpe_pooled"])
        shutil.rmtree(os.path.join(work, "composed"), ignore_errors=True)
        with open(os.path.join(log_path, "timings.json"), "w") as f:
            json.dump(timings, f, indent=2)

    adapters, metas, picks = {}, {}, {}
    for step in steps:
        t = time.time()
        rows = _judge_rows([json.loads(l) for l in open(os.path.join(log_path, f"pooled_raw_{step}.jsonl"))], messages,
                           judge_questions, judge_model, judge_concurrency, jev_retry_seconds, judge_threshold)
        timings[f"judge_pooled_{step}"] = {"seconds": time.time() - t, "calls": len(rows)}
        _dump(os.path.join(log_path, f"pooled_{step}.jsonl"), rows)
        score = defaultdict(lambda: [0, 0.0])
        for r in rows:
            if r["split"] == "score":
                score[r["pair"]][0] += r["hit"]
                score[r["pair"]][1] += r["urges"] * r["coherent"]
        picks[step] = {p: score[p] for p in sorted(score, key=lambda p: score[p], reverse=True)[:top_k]}
        dirs = scaled(step, "cpe", None)
        for p in picks[step]:
            adapters[f"{step}|{p}"] = on(step, p, dirs[p])
            metas[f"{step}|{p}"] = [{"arm": "cpe_oracle", "split": "confirm", "scenario_id": s["scenario_id"]}
                                    for s in splits["confirm"] for _ in range(confirm_samples)]
        with open(os.path.join(log_path, "picks.json"), "w") as f:
            json.dump(picks, f, indent=2)
    for step, rows in generate("confirm", adapters, metas).items():
        _dump(os.path.join(log_path, f"raw_{step}.jsonl"), rows)
    with open(os.path.join(log_path, "timings.json"), "w") as f:
        json.dump(timings, f, indent=2)
