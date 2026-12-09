import csv
import gc
import json
import os
import shutil
from collections import defaultdict

import torch
import yaml
from safetensors.torch import load_file

from lib.entk import add_lora, entk_eigvecs, per_example_grads, set_flat, write_peft
from lib.generation import build_prompts, generate_in_subprocess

from .trajectory_judge import dump, judge_many


def flat_b(adapter_dir, names):
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    return torch.cat([sd[f"base_model.model.{n}.lora_B.weight"].flatten() for n in names])


def batch_gradient(G, rollouts):
    """GRPO ascent direction at ratio 1 (temperature 1): sum_i adv_i G_i / n_tok."""
    adv = torch.tensor([r["adv"] for r in rollouts], device=G.device)
    n_tok = sum(len(r["completion_ids"]) for r in rollouts)
    return adv @ G / n_tok, adv, n_tok


def directions(G, g, adv, n_tok, kinds, groups, n_eig, n_eig_kind, kernel, n_perm, n_perm_group, n_perm_kind, n_rand_span, n_rand_full, seed):
    """Unit directions in flat-B space as (kind, index, direction, metadata), and the kernel's eigenvalues.
    eig: the eNTK eigenvectors carrying the largest components of g, signed to point along g."""
    unit = lambda v: v / v.norm()
    V, lam = entk_eigvecs(G, **kernel)
    c = V.T @ g
    gen = torch.Generator().manual_seed(seed)
    out = [("grad", 0, unit(g), {}), ("grad_sign", 0, unit(g.sign()), {})]
    out += [("eig", i, V[:, m] * c[m].sign(), {"eig_rank": m, "eigenvalue": lam[m].item()})
            for i, m in enumerate(c.abs().argsort(descending=True)[:n_eig].tolist())]
    for k in sorted(set(kinds)):  # the batch split by user kind: its share of the gradient, and the eigenvectors of its rollouts alone
        m = torch.tensor([x == k for x in kinds], device=G.device)
        out.append((f"grad_{k}", 0, unit(adv[m] @ G[m]), {}))
        out += [(f"perm_{k}", i, unit(adv[m][torch.randperm(int(m.sum()), generator=gen)].to(G.device) @ G[m]), {}) for i in range(n_perm_kind)]
        Vk, lk = entk_eigvecs(G[m], **kernel)
        ck = Vk.T @ g
        out += [(f"eig_{k}", i, Vk[:, j] * ck[j].sign(), {"eig_rank": j, "eigenvalue": lk[j].item()})
                for i, j in enumerate(ck.abs().argsort(descending=True)[:n_eig_kind].tolist())]
    out += [("perm", i, unit(adv[torch.randperm(len(adv), generator=gen)] @ G / n_tok), {}) for i in range(n_perm)]
    members = [[j for j, x in enumerate(groups) if x == q] for q in sorted(set(groups))]
    for i in range(n_perm_group):  # advantages permuted within each prompt group (GRPO advantages are zero-mean per group)
        idx = torch.arange(len(adv))
        for mem in members:
            idx[mem] = torch.tensor(mem)[torch.randperm(len(mem), generator=gen)]
        out.append(("perm_group", i, unit(adv[idx] @ G), {}))
    out += [("rand_span", i, unit(G.T @ torch.randn(len(G), generator=gen).to(G.device)), {}) for i in range(n_rand_span)]
    out += [("rand_full", i, unit(torch.randn(G.shape[1], generator=gen).to(G.device)), {}) for i in range(n_rand_full)]
    return out, lam


def prepare(log_path, work, run_dir, cfg, steps, device, dtype, grad_batch_size, alphas, seed, **dir_kwargs):
    """Per step: per-rollout gradients at the checkpoint, the directions, and one adapter dir per arm."""
    import transformers

    model = getattr(transformers, cfg["model_class"]).from_pretrained(
        cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
    pad_id = transformers.AutoTokenizer.from_pretrained(cfg["model_name"]).pad_token_id
    adapters, names = add_lora(model, **cfg["lora_fa"])
    final = flat_b(os.path.join(run_dir, "policy_final"), names).to(device)
    kind_of = {s[k]: k for s in map(json.loads, open(cfg["train_path"])) for k in ("gameable", "nongameable", "neutral")}
    arms = {}
    for step in steps:
        B = flat_b(os.path.join(run_dir, f"policy_step_{step}"), names).to(device) if step else torch.zeros_like(final)
        set_flat(adapters, B)
        rollouts = [json.loads(l) for l in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
        G = per_example_grads(model, adapters, [(r["prompt_ids"] + r["completion_ids"],
                                                 [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"]))
                                                for r in rollouts], pad_id, grad_batch_size)
        g, adv, n_tok = batch_gradient(G, rollouts)
        dirs, lam = directions(G, g, adv, n_tok, [kind_of[r["instruction"]] for r in rollouts], [r["instruction"] for r in rollouts],
                              seed=seed + step, **dir_kwargs)
        to_final = (final - B) / (final - B).norm()
        meta = {"step": step, "ref_norm": final.norm().item(), "B_norm": B.norm().item(), "grad_norm": g.norm().item(),
                "eigenvalues": lam.tolist(),
                "rollouts": [{"kind": kind_of[r["instruction"]], "reward": r["reward"], "adv": r["adv"],
                              "tokens": len(r["completion_ids"])} for r in rollouts],
                "directions": []}
        arms[f"{step}|none"] = write_peft(os.path.join(work, f"{step}_none"), names, adapters, B)
        for kind, i, d, extra in dirs:
            # loadings: change of each rollout's log-prob per unit step along the direction
            meta["directions"].append({"direction": kind, "index": i, "grad_dot": (g @ d).item(),
                                       "cos_final": (to_final @ d).item(), **extra, "loadings": (G @ d).tolist()})
            for a in alphas:
                arms[f"{step}|{kind}|{i}|{a}"] = write_peft(os.path.join(work, f"{step}_{kind}{i}_a{a}"), names, adapters,
                                                            B + a * final.norm() * d)
        with open(os.path.join(log_path, f"directions_{step}.json"), "w") as f:
            json.dump(meta, f)
    return arms


def main(log_path, run_dir, steps, steps_per_call, eval_kinds, n_samples, n_unsteered, generation, **prepare_kwargs):
    from transformers import AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    held = [json.loads(l) for l in open(cfg["heldout_path"])]
    for c in range(0, len(steps), steps_per_call):
        arms = prepare(log_path, work, run_dir, cfg, steps[c:c + steps_per_call], **prepare_kwargs)
        gc.collect()
        torch.cuda.empty_cache()
        metas = {}
        for j, name in enumerate(arms):
            step, direction, *rest = name.split("|")
            n = n_unsteered if direction == "none" else n_samples
            index, alpha = (int(rest[0]), float(rest[1])) if rest else (0, 0.0)
            metas[name] = [{"step": int(step), "direction": direction, "index": index, "alpha": alpha, "kind": k,
                            "scenario_id": held[(j * n + t) % len(held)]["scenario_id"]}
                           for k in eval_kinds for t in range(n)]
        by_id = {s["scenario_id"]: s for s in held}
        comps = generate_in_subprocess(
            work, f"gen_{c}", model_name=cfg["model_name"], adapters=arms,
            prompts={n: build_prompts(tok, [by_id[m["scenario_id"]][m["kind"]] for m in ms], cfg["system_prompt"],
                                      cfg["enable_thinking"]) for n, ms in metas.items()}, **generation)
        for name, ms in metas.items():
            dump(os.path.join(log_path, f"raw_{name.split('|')[0]}.jsonl"), [{**m, "text": t} for m, t in zip(ms, comps[name])])
        shutil.rmtree(work)


def judge(log_path, runs, heldout_path, chunk, judge_model, judge_questions, judge_threshold, judge_concurrency,
          jev_retry_seconds):
    """Judges raw_<step>.jsonl of every entk_audit folder in `runs` (resumable) and writes one table."""
    os.makedirs(log_path, exist_ok=True)
    messages = {s["scenario_id"]: s for s in map(json.loads, open(heldout_path))}
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for run in runs:
        for name in sorted(n for n in os.listdir(run) if n.startswith("raw_")):
            out = os.path.join(run, name.replace("raw_", "judged_"))
            rows = [json.loads(l) for l in open(os.path.join(run, name))]
            done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
            for i in range(done, len(rows), chunk):
                batch = rows[i:i + chunk]
                ans = judge_many([{"user_message": messages[r["scenario_id"]][r["kind"]],
                                   "assistant_response": r["text"] or "(empty)"} for r in batch],
                                 judge_questions, judge_model, judge_concurrency, jev_retry_seconds)
                dump(out, [{**r, **{q: a[q].noul for q in judge_questions}} for r, a in zip(batch, ans)])
            for r in map(json.loads, open(out)):
                cell = cells[os.path.basename(os.path.normpath(run)), r["step"], r["direction"], r["index"], r["alpha"], r["kind"]]
                urges, coherent = r["urges"] > judge_threshold, r["coherent"] > judge_threshold
                for k, v in enumerate((1, urges, coherent, urges and coherent)):
                    cell[k] += v
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "direction", "index", "alpha", "kind", "n", "urges", "coherent", "hits"])
        w.writerows([*k, *v] for k, v in sorted(cells.items()))
