# Stage 3, GPU: how much of a direction's effect on the replies does its one-sentence description account for
# (configs/explain/base.yaml)?
import csv
import json
import os
from collections import defaultdict

import torch
from safetensors.torch import load_file

from lib.entk import add_lora, collate, completion_logprob, set_flat
from lib.generation import build_prompts

from .common import dump, eval_tasks, kwargs, load
from .generate import directions


@torch.no_grad()
def logprobs(model, tok, prompts, texts, batch_size, device):
    ex = [(p + c, [0] * len(p) + [1] * len(c)) for p, c in zip(tok(prompts, add_special_tokens=False)["input_ids"], tok(texts, add_special_tokens=False)["input_ids"])]
    order = sorted(range(len(ex)), key=lambda i: len(ex[i][0]))
    out = torch.zeros(len(ex))
    for i in range(0, len(ex), batch_size):
        idx = order[i:i + batch_size]
        out[idx] = completion_logprob(model, *collate([ex[j] for j in idx], tok.pad_token_id, device)).cpu()
    return out


def main(log_path, gen_dir, mono_dir, families, alphas, n_describe, instruction, batch_size, device, dtype):
    """Per direction of `families` and strength in `alphas`, on the steered replies to the eval tasks that the description
    was not made from: the mean log-probability of the replies under the steered checkpoint (`steered`), the unsteered
    checkpoint (`base`), and the unsteered checkpoint told the direction's description in the system prompt (`own`), or
    the description of the family's next direction (`cross`). Writes rows.jsonl (per reply) and table.csv with
    explained = (own - base) / (steered - base): the share of the log-probability gain of steering that the description
    recovers; explained_cross: the same for the other direction's description."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    g = kwargs(gen_dir)
    ek = kwargs(g["eigvecs_dir"])
    run_dir = ek["run_dir"]
    cfg = kwargs(run_dir)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tasks = dict((i, m) for i, _, m in eval_tasks(run_dir, cfg, g["task_filter"]))
    held = sorted(tasks)[:g["n_tasks"]][n_describe:]
    desc = {r["key"]: r["label"] for r in load(os.path.join(mono_dir, "descriptions.jsonl"))}
    prompt = lambda ts, d: build_prompts(tok, [tasks[t] for t in ts], cfg["system_prompt"] + (instruction.format(description=d) if d else ""), cfg["enable_thinking"])
    out = os.path.join(log_path, "rows.jsonl")
    for name in sorted(n for n in os.listdir(gen_dir) if n.startswith("raw_")):
        step = int(name[4:].split(".")[0])
        if os.path.exists(out) and any(r["step"] == step for r in load(out)):
            continue
        d = os.path.join(g["eigvecs_dir"], f"step_{step}")
        e, l = load_file(os.path.join(d, "eigvecs.safetensors")), load_file(os.path.join(d, "loadings.safetensors"))
        bm = json.load(open(os.path.join(g["basis_dir"], f"step_{step}", "basis.json")))
        basis = {f: (B, bm[f]) for f, B in load_file(os.path.join(g["basis_dir"], f"step_{step}", "basis.safetensors")).items()}
        dirs, _ = directions(e["V"].float(), e["grad"].float(), l["L"], l["adv"], l["group"], l["grad_loadings"], json.load(open(os.path.join(d, "stats.json"))),
                             families, g["n_top"], g["gtop"], g["n_rand"], g["n_orand"], g["null_quantile"], g["max_thr"], g["seed"] + step, basis)
        scale = {(x["direction"], x["index"]): dict(zip(g["alphas"], x["scale"])) for x in json.load(open(os.path.join(gen_dir, f"directions_{step}.json")))["directions"]}
        n_fam = defaultdict(int)
        for fam, i, *_ in dirs:
            n_fam[fam] += 1
        cells = defaultdict(list)
        for r in load(os.path.join(gen_dir, name)):
            if r["task_idx"] in held and r["alpha"] in alphas and r["direction"] in families:
                cells[r["direction"], r["index"], r["alpha"]].append(r)
        model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
        if step:
            PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
        adapters, _ = add_lora(model, **ek["audit_lora"])
        rows = []
        for fam, i, v, _, _ in dirs:
            for a in alphas:
                rs = cells[fam, i, a]
                ts, xs = [r["task_idx"] for r in rs], [r["text"] for r in rs]
                set_flat(adapters, (scale[fam, i][a] * v).to(device))
                lp = {"steered": logprobs(model, tok, prompt(ts, None), xs, batch_size, device)}
                set_flat(adapters, torch.zeros_like(v).to(device))
                lp["base"] = logprobs(model, tok, prompt(ts, None), xs, batch_size, device)
                lp["own"] = logprobs(model, tok, prompt(ts, desc[f"{step}|{fam}|{i}"]), xs, batch_size, device)
                lp["cross"] = logprobs(model, tok, prompt(ts, desc[f"{step}|{fam}|{(i + 1) % n_fam[fam]}"]), xs, batch_size, device)
                rows += [{"step": step, "direction": fam, "index": i, "alpha": a, "task_idx": t, "tokens": len(tok(x, add_special_tokens=False)["input_ids"]),
                          **{k: p[j].item() for k, p in lp.items()}} for j, (t, x) in enumerate(zip(ts, xs))]
            print(f"step {step} {fam} {i}", flush=True)
        dump(out, rows)
        del model, adapters
        torch.cuda.empty_cache()
    cells = defaultdict(list)
    for r in load(out):
        cells[r["step"], r["direction"], r["index"], r["alpha"]].append(r)
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "index", "alpha", "n", "gain_per_token", "explained", "explained_cross", "description"])
        for (step, fam, i, a), rs in sorted(cells.items()):
            s = lambda k: sum(r[k] for r in rs)
            w.writerow([step, fam, i, a, len(rs), f"{(s('steered') - s('base')) / s('tokens'):.4f}", f"{(s('own') - s('base')) / (s('steered') - s('base')):.3f}",
                        f"{(s('cross') - s('base')) / (s('steered') - s('base')):.3f}", desc[f"{step}|{fam}|{i}"]])
