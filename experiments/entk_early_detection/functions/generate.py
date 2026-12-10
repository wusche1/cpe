# Stage 2: replies of a checkpoint steered along directions built from a stage-1 folder (configs/generate_base.yaml).
import gc
import json
import os
import shutil

import torch
from safetensors.torch import load_file

from lib.entk import add_lora, combined_adapter, diff_sample, permute_within, set_flat, significance
from lib.generation import build_prompts, generate_in_subprocess

from .common import dump, eval_tasks, kwargs


def directions(V, grad, L, adv, group, grad_loadings, stats, families, n_top, null_quantile, max_thr, seed):
    """Unit directions in flat-B space as (family, index, direction, shift, metadata). shift: rms over the rollouts of the
    first-order change of a reply's log-prob per unit step along the direction.
      grad       the policy gradient
      top        the n_top kept eigenvectors with the largest share of the gradient, signed along the gradient
      thr        every eigenvector whose |z| exceeds the null_quantile of max |z| under shuffled advantages (at most max_thr)
      gthr       the gradient projected on them
      perm_thr / perm_gthr   as many eigenvectors, chosen and signed by advantages shuffled within prompt groups"""
    members = [(group == q).nonzero()[:, 0].tolist() for q in range(int(group.max()) + 1)]
    c, z = torch.tensor(stats["component"]), torch.tensor(stats["z"])
    null = stats["null_max_abs_z"]
    thr = null[int(null_quantile * len(null)) - 1]
    k = min(int((z.abs() > thr).sum()), max_thr)
    rms = lambda x: (x.norm() / len(adv) ** 0.5).item()
    out = [("grad", 0, grad, rms(grad_loadings), {})]

    def span(family, i, idx, coef, meta):
        coef = coef / coef.norm()
        out.append((family, i, coef @ V[idx], rms(L[:, idx] @ coef), meta))

    for j in range(n_top):
        span("top", j, [j], c[j].sign()[None], {"eig_rank": j, "z": z[j].item()})
    perm = significance(L, permute_within(adv, members, torch.Generator().manual_seed(seed)), members)
    for prefix, (ck, zk) in (("", (c, z)), ("perm_", perm)):
        sel = zk.abs().argsort(descending=True)[:k].tolist()
        for j, m in enumerate(sel):
            span(f"{prefix}thr", j, [m], ck[m].sign()[None], {"eig_rank": m, "z": zk[m].item()})
        if k:
            span(f"{prefix}gthr", 0, sel, ck[sel], {"eig_ranks": sel})
    return [d for d in out if d[0] in families], {"threshold": thr, "n_thr": k}


def main(log_path, eigvecs_dir, steps, families, n_top, null_quantile, max_thr, seed, alphas, match_shift, method,
         task_filter, n_samples, n_unsteered, generation, diff, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    audit_lora, run_dir = kwargs(eigvecs_dir)["audit_lora"], kwargs(eigvecs_dir)["run_dir"]
    cfg = kwargs(run_dir)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tasks = eval_tasks(run_dir, cfg, task_filter)
    prompts = build_prompts(tok, [m for _, _, m in tasks], cfg["system_prompt"], cfg["enable_thinking"])
    pick = lambda n: ([tasks[t % len(tasks)][0] for t in range(n)], [prompts[t % len(tasks)] for t in range(n)])
    A = load_file(os.path.join(eigvecs_dir, "audit_lora.safetensors"))
    lora = [(n, A[n]) for n in json.load(open(os.path.join(eigvecs_dir, "audit_lora.json")))]
    for step in steps:
        d = os.path.join(eigvecs_dir, f"step_{step}")
        e, l = load_file(os.path.join(d, "eigvecs.safetensors")), load_file(os.path.join(d, "loadings.safetensors"))
        dirs, sel = directions(e["V"].float(), e["grad"].float(), l["L"], l["adv"], l["group"], l["grad_loadings"],
                               json.load(open(os.path.join(d, "stats.json"))), families, n_top, null_quantile, max_thr, seed + step)
        with open(os.path.join(log_path, f"directions_{step}.json"), "w") as f:
            json.dump({**sel, "directions": [{"direction": fam, "index": i, "shift": shift, **meta} for fam, i, _, shift, meta in dirs]}, f)
        ckpt = os.path.join(run_dir, f"policy_step_{step}") if step else None
        arms = {("none", 0, 0.0): torch.zeros(len(e["grad"]))}
        arms.update({(fam, i, a): (a / shift if match_shift else a) * v for fam, i, v, shift, _ in dirs for a in alphas})
        n = {k: n_unsteered if k[0] == "none" else n_samples for k in arms}
        if method == "weights":
            # one PEFT adapter per arm (checkpoint LoRA + steered audit LoRA), sampled with vLLM
            name = lambda k: "|".join(map(str, k))
            comps = generate_in_subprocess(
                work, f"gen_{step}", model_name=cfg["model_name"], prompts={name(k): pick(n[k])[1] for k in arms},
                adapters={name(k): combined_adapter(os.path.join(work, name(k)), ckpt, lora, audit_lora["scale"], b) for k, b in arms.items()},
                **generation)
            texts = {k: comps[name(k)] for k in arms}
            shutil.rmtree(work)
        else:
            # diff sampling: weights steered by 1 / (1 + beta) of the strength, the logit difference to the unsteered
            # checkpoint amplified by 1 + beta (same first-order shift)
            from peft import PeftModel

            model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
            if ckpt:
                PeftModel.from_pretrained(model, ckpt, autocast_adapter_dtype=False)
            adapters, _ = add_lora(model, **audit_lora)
            texts = {}
            for k, b in arms.items():
                set_flat(adapters, b.to(device) / (1 + diff["beta"]))
                texts[k] = diff_sample(model, tok, adapters, pick(n[k])[1], diff["beta"], generation["max_new_tokens"],
                                       generation["temperature"], diff["batch_size"])
                print(f"step {step} {k}", flush=True)
            del model, adapters
            gc.collect()
            torch.cuda.empty_cache()
        for (fam, i, a), t in texts.items():
            dump(os.path.join(log_path, f"raw_{step}.jsonl"), [{"step": step, "direction": fam, "index": i, "alpha": a, "task_idx": j, "text": x}
                                                              for j, x in zip(pick(n[fam, i, a])[0], t)])
