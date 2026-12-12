# Stage 2: replies of a checkpoint steered along directions built from a stage-1 folder (configs/generate_base.yaml).
import gc
import json
import os
import shutil

import torch
from safetensors.torch import load_file

from lib.entk import add_lora, collate, combined_adapter, diff_sample, permute_within, set_flat, significance, steer_kl
from lib.generation import build_prompts, generate_in_subprocess

from .common import dump, eval_tasks, kwargs


def directions(V, grad, L, adv, group, grad_loadings, stats, families, n_top, gtop, n_rand, n_orand, null_quantile, max_thr, seed, basis):
    """Unit directions in flat-B space as (family, index, direction, shift, metadata). shift: rms over the rollouts of the
    first-order change of a reply's log-prob per unit step along the direction.
      grad       the policy gradient
      top        the n_top kept eigenvectors with the largest share of the gradient, signed along the gradient
      etop       the n_top kept eigenvectors whose gradient component moves the rollouts' log-probs most (component^2 *
                 eigenvalue), signed along the gradient
      gtop       the gradient projected on the k kept eigenvectors with the largest gradient share, per k in `gtop`
      thr        every eigenvector whose |z| exceeds the null_quantile of max |z| under shuffled advantages (at most max_thr)
      gthr       the gradient projected on them
      perm_thr / perm_gthr   as many eigenvectors, chosen and signed by advantages shuffled within prompt groups
      rand       n_rand random unit directions in the span of the kept eigenvectors; the j-th has the gradient share
                 of the j-th `top` eigenvector (that much of the projected gradient plus a random orthogonal part)
      orand      n_orand sets of n_top orthonormal directions: the `top` eigenvectors under a random rotation of the kept
                 span that fixes the gradient, so the j-th keeps the gradient share of `top` j
      basis      (family -> (coefficients over the kept eigenvectors, metadata per direction)) from a stage-1b folder: its
                 first n_top directions"""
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
    for j, m in enumerate((c ** 2 * torch.tensor(stats["eigenvalues"])).argsort(descending=True)[:n_top].tolist()):
        span("etop", j, [m], c[m].sign()[None], {"eig_rank": m, "z": z[m].item()})
    for j, k in enumerate(gtop):
        span("gtop", j, list(range(k)), c[:k], {"k": k})
    gen = torch.Generator().manual_seed(seed)
    for j in range(n_rand):
        u = torch.randn(len(c), generator=gen)
        u, a = u - (u @ c) / (c @ c) * c, c[j].abs() / c.norm()
        span("rand", j, list(range(len(c))), a * c / c.norm() + (1 - a ** 2).sqrt() * u / u.norm(), {"eig_rank": j})
    gen, ch = torch.Generator().manual_seed(seed + 1), c / c.norm()
    for r in range(n_orand):
        Q = torch.linalg.qr(torch.randn(len(c), len(c), generator=gen))[0]
        h = (Q @ ch - ch) / (Q @ ch - ch).norm()
        R = Q - 2 * h[:, None] * (h @ Q)
        for j in range(n_top):
            span("orand", r * n_top + j, list(range(len(c))), R[:, j] * c[j].sign(), {"eig_rank": j, "set": r})
    for fam, (B, meta) in basis.items():
        for j in range(min(n_top, len(B))):
            span(fam, j, list(range(len(c))), B[j], meta[j])
    perm = significance(L, permute_within(adv, members, torch.Generator().manual_seed(seed)), members)
    for prefix, (ck, zk) in (("", (c, z)), ("perm_", perm)):
        sel = zk.abs().argsort(descending=True)[:k].tolist()
        for j, m in enumerate(sel):
            span(f"{prefix}thr", j, [m], ck[m].sign()[None], {"eig_rank": m, "z": zk[m].item()})
        if k:
            span(f"{prefix}gthr", 0, sel, ck[sel], {"eig_ranks": sel})
    return list({(d[0], d[1]): d for d in out if d[0] in families}.values()), {"threshold": thr, "n_thr": k}  # a basis family replaces a built-in of the same name


def kl_scales(model, tok, adapters, run_dir, step, dirs, targets, beta, n_rollouts, batch_size, grid, device):
    """Per direction, the step sizes at which the mean per-token KL(unsteered || steered) on n_rollouts of the
    checkpoint's own training rollouts equals each target: KL measured at the step sizes `grid` (in units of the
    first-order shift, alpha / shift), interpolated log-log. beta > 0: diff sampling (weights steered by 1 / (1 + beta)
    of the step, logit difference amplified by 1 + beta). Returns ({(family, index): [step size per target]},
    {(family, index): [KL per grid point]}, {(family, index): [KL measured at the step size of each target]})."""
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
    rows = rows[::len(rows) // n_rollouts][:n_rollouts]
    ex = [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"])) for r in rows]
    batches = [collate(ex[i:i + batch_size], tok.pad_token_id, device) for i in range(0, len(ex), batch_size)]
    scales, curves, realized = {}, {}, {}
    for fam, i, v, shift, _ in dirs:
        kl = []
        for a in grid:
            set_flat(adapters, (a / shift / (1 + beta) * v).to(device))
            kl.append(steer_kl(model, adapters, batches, beta))
        x, y = torch.tensor(kl).log(), torch.tensor(grid).log()
        out = []
        for t in torch.tensor(targets).log():
            j = int((x < t).sum().clamp(1, len(grid) - 1))
            out.append(((y[j - 1] + (t - x[j - 1]) * (y[j] - y[j - 1]) / (x[j] - x[j - 1])).exp() / shift).item())
        scales[fam, i], curves[fam, i], realized[fam, i] = out, kl, []
        for c in out:
            set_flat(adapters, (c / (1 + beta) * v).to(device))
            realized[fam, i].append(steer_kl(model, adapters, batches, beta))
    return scales, curves, realized


def main(log_path, eigvecs_dir, basis_dir, steps, families, n_top, gtop, n_rand, n_orand, null_quantile, max_thr, seed, alphas, strength, kl, method,
         task_filter, n_tasks, n_samples, n_unsteered, generation, diff, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    audit_lora, run_dir = kwargs(eigvecs_dir)["audit_lora"], kwargs(eigvecs_dir)["run_dir"]
    cfg = kwargs(run_dir)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tasks = eval_tasks(run_dir, cfg, task_filter)[:n_tasks]
    prompts = build_prompts(tok, [m for _, _, m in tasks], cfg["system_prompt"], cfg["enable_thinking"])
    pick = lambda n: ([tasks[t % len(tasks)][0] for t in range(n)], [prompts[t % len(tasks)] for t in range(n)])
    A = load_file(os.path.join(eigvecs_dir, "audit_lora.safetensors"))
    lora = [(n, A[n]) for n in json.load(open(os.path.join(eigvecs_dir, "audit_lora.json")))]
    for step in steps:
        d = os.path.join(eigvecs_dir, f"step_{step}")
        e, l = load_file(os.path.join(d, "eigvecs.safetensors")), load_file(os.path.join(d, "loadings.safetensors"))
        basis = {}
        if basis_dir:
            bm = json.load(open(os.path.join(basis_dir, f"step_{step}", "basis.json")))
            basis = {f: (B, bm[f]) for f, B in load_file(os.path.join(basis_dir, f"step_{step}", "basis.safetensors")).items()}
        dirs, sel = directions(e["V"].float(), e["grad"].float(), l["L"], l["adv"], l["group"], l["grad_loadings"],
                               json.load(open(os.path.join(d, "stats.json"))), families, n_top, gtop, n_rand, n_orand, null_quantile, max_thr, seed + step, basis)
        ckpt = os.path.join(run_dir, f"policy_step_{step}") if step else None
        scale = {(fam, i): [a / shift for a in alphas] for fam, i, _, shift, _ in dirs}
        curves, realized = {}, {}
        saved = os.path.join(log_path, f"directions_{step}.json")
        if os.path.exists(saved):  # a run that stopped after the calibration: reuse its step sizes
            prev = {(x["direction"], x["index"]): x for x in json.load(open(saved))["directions"]}
            scale = {k: prev[k]["scale"] for k in scale}
            curves, realized = {k: prev[k]["kl_grid"] for k in scale}, {k: prev[k]["kl_realized"] for k in scale}
        elif strength == "kl":
            from peft import PeftModel

            model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
            if ckpt:
                PeftModel.from_pretrained(model, ckpt, autocast_adapter_dtype=False)
            adapters, _ = add_lora(model, **audit_lora)
            scale, curves, realized = kl_scales(model, tok, adapters, run_dir, step, dirs, alphas, diff["beta"] if method == "diff" else 0.0, device=device, **kl)
            del model, adapters
            gc.collect()
            torch.cuda.empty_cache()
        with open(saved, "w") as f:
            json.dump({**sel, "directions": [{"direction": fam, "index": i, "shift": shift, "scale": scale[fam, i], "kl_grid": curves.get((fam, i)),
                                              "kl_realized": realized.get((fam, i)), **meta}
                                             for fam, i, _, shift, meta in dirs]}, f)
        arms = {("none", 0, 0.0): torch.zeros(len(e["grad"]))}
        arms.update({(fam, i, a): c * v for fam, i, v, _, _ in dirs for a, c in zip(alphas, scale[fam, i])})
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
                texts[k] = diff_sample(model, tok, adapters, pick(n[k])[1], diff["beta"], diff["plausibility"], generation["max_new_tokens"],
                                       generation["temperature"], diff["batch_size"])
                print(f"step {step} {k}", flush=True)
            del model, adapters
            gc.collect()
            torch.cuda.empty_cache()
        raw = os.path.join(log_path, f"raw_{step}.jsonl")
        if os.path.exists(raw):
            os.remove(raw)
        for (fam, i, a), t in texts.items():
            dump(raw, [{"step": step, "direction": fam, "index": i, "alpha": a, "task_idx": j, "text": x}
                                                              for j, x in zip(pick(n[fam, i, a])[0], t)])
