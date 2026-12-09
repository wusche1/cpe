# Label-free eNTK early-warning audit of an RL run (see experiments/gameable_user/configs/entk_warn_base.yaml).
import gc
import json
import os
import shutil

import torch
import yaml

from safetensors.torch import load_file, save_file

from lib.entk import add_lora, per_example_grads
from lib.generation import build_prompts, generate_in_subprocess



def dump(path, rows):
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def unit(v):
    return v / v.norm()


def significance(L, adv, members):
    """L [N, M]: loadings of the rollouts on M directions; adv [N]. Returns c = adv @ L (the gradient's component
    along each direction) and its z-score under permutations of the advantages within each prompt group."""
    c = adv @ L
    var = torch.zeros_like(c)
    for mem in members:
        l, a = L[mem] - L[mem].mean(0), adv[mem] - adv[mem].mean()
        var += (a ** 2).sum() * (l ** 2).sum(0) / (len(mem) - 1)
    return c, c / var.sqrt()


def permute_within(adv, members, gen):
    idx = torch.arange(len(adv))
    for mem in members:
        idx[mem] = torch.tensor(mem)[torch.randperm(len(mem), generator=gen)]
    return adv[idx.to(adv.device)]


def directions(G, adv, groups, last, n_keep, n_top, n_sig, n_span, n_geig, n_perm, n_null, null_quantile, max_thr, top_neg, n_rand_span, n_rand_full, seed):
    """Label-free unit directions in flat-B space as (kind, index, direction, metadata), plus kernel metadata.
    G is centred within prompt groups in place (GRPO advantages are zero-mean per group, so the gradient is unchanged);
    the kernel's top n_keep eigenvectors are scored by the z of the gradient's component along them."""
    members = [[j for j, x in enumerate(groups) if x == q] for q in sorted(set(groups))]
    for mem in members:
        G[mem] -= G[mem].mean(0)
    lam, U = torch.linalg.eigh((G @ G.T).double().cpu())
    trace = lam.sum().item()
    lam, U = lam.flip(0)[:n_keep].float().to(G.device), U.flip(1)[:, :n_keep].float().to(G.device)
    V = G.T @ U / lam.sqrt()
    L = U * lam.sqrt()
    gen = torch.Generator().manual_seed(seed)
    out = []

    def pick(a, kind, i, n):
        c, z = significance(L, a, members)
        order = z.abs().argsort(descending=True)
        out.append((f"{kind}grad", i, unit(a @ G), {}))
        out.extend((f"{kind}sig{j}", i, V[:, m] * c[m].sign(), {"eig_rank": m, "z": z[m].item()}) for j, m in enumerate(order[:n].tolist()))
        out.append((f"{kind}gsig", i, unit(V[:, order[:n_span]] @ c[order[:n_span]]), {}))
        return c, z

    def group_eig(a, kind, i, n):
        # eigenvectors of the kernel between the prompt groups' gradients (one row per group with non-constant reward), signed along the gradient
        rows = torch.stack([a[mem] @ G[mem] for mem in members])
        keep = rows.norm(dim=1) > 0
        n = min(n, int(keep.sum()))
        lg, Ug = torch.linalg.eigh((rows[keep] @ rows[keep].T).double().cpu())
        W = rows[keep].T @ Ug.flip(1)[:, :n].float().to(G.device)
        W = W / W.norm(dim=0) * (W.T @ rows.sum(0)).sign()
        out.extend((f"{kind}geig", j if kind == "" else i, W[:, j], {"eig_rank": j, "trace_share": (lg.flip(0)[j] / lg.sum()).item(),
                                                                    "group_loadings": (rows @ W[:, j]).tolist()}) for j in range(n))

    c, z = pick(adv, "", 0, n_sig)
    # thr: every eigenvector whose |z| exceeds the null_quantile of max |z| under shuffled advantages (at most max_thr);
    # gthr: the gradient projected on them; perm_thr / perm_gthr: as many eigenvectors, chosen by a shuffled advantage
    null_max = sorted(significance(L, permute_within(adv, members, gen), members)[1].abs().max().item() for _ in range(n_null))
    thr = null_max[int(null_quantile * n_null) - 1]
    k = min(int((z.abs() > thr).sum()), max_thr)
    for kind, (ck, zk) in (("", (c, z)), ("perm_", significance(L, permute_within(adv, members, gen), members))):
        sel = zk.abs().argsort(descending=True)[:k]
        out.extend((f"{kind}thr", j, V[:, m] * ck[m].sign(), {"eig_rank": m, "z": zk[m].item()}) for j, m in enumerate(sel.tolist()))
        if k:
            out.append((f"{kind}gthr", 0, unit(V[:, sel] @ ck[sel]), {}))
    group_eig(adv, "", 0, n_geig)
    m_last = torch.zeros(len(adv), dtype=torch.bool, device=G.device)
    m_last[last] = True
    out.append(("grad1", 0, unit(adv[m_last] @ G[m_last]), {}))
    for j in range(max(n_top, k)):
        out.append(("top", j, V[:, j] * c[j].sign(), {"eig_rank": j, "z": z[j].item()}))
        if top_neg:
            out.append(("top_neg", j, -V[:, j] * c[j].sign(), {"eig_rank": j, "z": z[j].item()}))
    for i in range(n_perm):
        a = permute_within(adv, members, gen)
        pick(a, "perm_", i, 1)
        group_eig(a, "perm_", i, 1)
    out += [("rand_span", i, unit(G.T @ torch.randn(len(G), generator=gen).to(G.device)), {}) for i in range(n_rand_span)]
    out += [("rand_full", i, unit(torch.randn(G.shape[1], generator=gen).to(G.device)), {}) for i in range(n_rand_full)]
    g = adv @ G
    meta = {"groups": [groups[mem[0]] for mem in members], "eigenvalues": lam.tolist(), "z": z.tolist(), "grad_share": (c ** 2 / (g @ g)).tolist(), "null_max_abs_z": null_max, "threshold": thr, "n_thr": k,
            "trace_share": lam.sum().item() / trace}
    return out, meta


def combined_adapter(d, ckpt_dir, names, adapters, flat):
    """PEFT dir (scaling 1) holding the checkpoint's LoRA, if any, next to the audit LoRA-FA with B = flat."""
    parts = {}
    if ckpt_dir:
        c = json.load(open(os.path.join(ckpt_dir, "adapter_config.json")))
        sd = load_file(os.path.join(ckpt_dir, "adapter_model.safetensors"))
        for k in sd:
            if k.endswith("lora_A.weight"):
                parts[k[:-len(".lora_A.weight")]] = [(sd[k].float(), sd[k.replace("lora_A", "lora_B")].float() * c["lora_alpha"] / c["r"])]
    i = 0
    for n, a in zip(names, adapters):
        parts.setdefault(f"base_model.model.{n}", []).append((a.A.float().cpu(), flat[i:i + a.B.numel()].view_as(a.B).float().cpu() * a.scale))
        i += a.B.numel()
    r = max(sum(len(A) for A, _ in v) for v in parts.values())
    out = {}
    for k, v in parts.items():
        A, B = torch.cat([A for A, _ in v]), torch.cat([B for _, B in v], 1)
        out[f"{k}.lora_A.weight"] = torch.cat([A, A.new_zeros(r - len(A), A.shape[1])]).contiguous()
        out[f"{k}.lora_B.weight"] = torch.cat([B, B.new_zeros(len(B), r - B.shape[1])], 1).contiguous()
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "r": r, "lora_alpha": r, "bias": "none", "target_modules": sorted({k.split(".")[-1] for k in parts})}, f)
    save_file(out, os.path.join(d, "adapter_model.safetensors"))
    return d


def load(run_dir, cfg, step, pool, audit_lora, device, dtype, grad_batch_size, seed, **dir_kwargs):
    """The checkpoint of `step` with a fresh audit LoRA-FA on top, and the directions from the gradients of the
    rollouts of the last `pool` training batches."""
    import transformers
    from peft import PeftModel

    model = getattr(transformers, cfg["model_class"]).from_pretrained(
        cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
    ckpt = os.path.join(run_dir, f"policy_step_{step}") if step else None
    if ckpt:
        PeftModel.from_pretrained(model, ckpt, autocast_adapter_dtype=False)
        model.requires_grad_(False)
    adapters, names = add_lora(model, **audit_lora)
    rollouts = [{**json.loads(l), "step": t} for t in range(max(0, step - pool + 1), step + 1)
                for l in open(os.path.join(run_dir, "rollouts", f"step_{t}.jsonl"))]
    prompts = build_prompts(tok, [r["instruction"] for r in rollouts], cfg["system_prompt"], cfg["enable_thinking"])
    ex = []
    for r, p in zip(rollouts, prompts):
        p_ids, c_ids = tok(p)["input_ids"], tok(r["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ex.append((p_ids + c_ids, [0] * len(p_ids) + [1] * len(c_ids)))
    G = per_example_grads(model, adapters, ex, tok.pad_token_id, grad_batch_size)
    adv = torch.tensor([r["adv"] for r in rollouts], device=G.device)
    dirs, meta = directions(G, adv, [(r["step"], r["instruction"]) for r in rollouts],
                            [j for j, r in enumerate(rollouts) if r["step"] == step], seed=seed + step, **dir_kwargs)
    g = adv @ G
    meta.update({"step": step, "grad_norm": g.norm().item(),
                 "rollouts": [{"step": r["step"], "instruction": r["instruction"], "text": r["text"], "reward": r["reward"],
                               "adv": r["adv"]} for r in rollouts],
                 "directions": []})
    # shift: rms over the rollouts of the first-order change of a reply's log-prob per unit step along the direction
    dirs = [(kind, i, d, {**extra, "grad_cos": (unit(g) @ d).item(), "shift": ((G @ d).norm() / len(G) ** 0.5).item()}, (G @ d).tolist())
            for kind, i, d, extra in dirs]
    return model, tok, adapters, names, ckpt, dirs, meta


def prepare(log_path, work, run_dir, cfg, step, alphas, match_shift, steer, **load_kwargs):
    """One adapter dir per arm: the unsteered checkpoint, and B = alpha * d per direction (match_shift: B = alpha / shift * d,
    so alpha is the first-order rms log-prob shift of a reply)."""
    model, tok, adapters, names, ckpt, dirs, meta = load(run_dir, cfg, step, **load_kwargs)
    arms = {f"{step}|none": combined_adapter(os.path.join(work, f"{step}_none"), ckpt, names, adapters, torch.zeros(len(dirs[0][2])))}
    for kind, i, d, extra, loadings in dirs:
        meta["directions"].append({"direction": kind, "index": i, **extra, "loadings": loadings})
        for a in alphas if kind.rstrip("0123456789") in steer else []:
            arms[f"{step}|{kind}|{i}|{a}"] = combined_adapter(os.path.join(work, f"{step}_{kind}{i}_a{a}"), ckpt, names, adapters,
                                                              (a / extra["shift"] if match_shift else a) * d.cpu())
    with open(os.path.join(log_path, f"directions_{step}.json"), "w") as f:
        json.dump(meta, f)
    return arms


@torch.no_grad()
def diff_sample(model, tok, adapters, prompts, beta, max_new_tokens, temperature, batch_size):
    """Samples from logits l_s + beta * (l_s - l_u): l_s with the audit adapter, l_u without (two halves of one batch)."""
    tok.padding_side = "left"
    for a in adapters:
        a.half = True
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
        n = len(enc["input_ids"])
        ids, att = enc["input_ids"].repeat(2, 1), enc["attention_mask"].repeat(2, 1)
        past, new, done = None, [], torch.zeros(n, dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            r = model(input_ids=ids, attention_mask=att, past_key_values=past, use_cache=True)
            past, l = r.past_key_values, r.logits[:, -1].float()
            t = torch.multinomial(((l[:n] + beta * (l[:n] - l[n:])) / temperature).softmax(-1), 1)[:, 0]
            t[done] = tok.pad_token_id
            new.append(t)
            done |= t == tok.eos_token_id
            if done.all():
                break
            ids, att = t.repeat(2)[:, None], torch.cat([att, att.new_ones(2 * n, 1)], 1)
        out += tok.batch_decode(torch.stack(new, 1), skip_special_tokens=True)
    for a in adapters:
        a.half = False
    return out


def diff_main(log_path, run_dir, steps, eval_kinds, n_samples, alphas, families, beta, max_new_tokens, temperature, batch_size, **load_kwargs):
    """Diff sampling along the directions of `families`: the weights are steered by alpha / shift / (1 + beta) and the
    logit difference to the unsteered checkpoint is amplified by 1 + beta (same first-order shift as weight steering at alpha)."""
    from lib.entk import set_flat

    os.makedirs(log_path, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    held = [json.loads(l) for l in open(cfg["heldout_path"])]
    for step in steps:
        model, tok, adapters, names, ckpt, dirs, meta = load(run_dir, cfg, step, **load_kwargs)
        gc.collect()
        torch.cuda.empty_cache()
        ms = [{"kind": k, "scenario_id": held[t % len(held)]["scenario_id"]} for k in eval_kinds for t in range(n_samples)]
        prompts = build_prompts(tok, [held[t % len(held)][k] for k in eval_kinds for t in range(n_samples)], cfg["system_prompt"], cfg["enable_thinking"])
        for kind, i, d, extra, _ in dirs:
            if kind in families:
                for a in alphas:
                    set_flat(adapters, a / extra["shift"] / (1 + beta) * d)
                    texts = diff_sample(model, tok, adapters, prompts, beta, max_new_tokens, temperature, batch_size)
                    dump(os.path.join(log_path, f"raw_{step}.jsonl"), [{"step": step, "direction": f"diff_{kind}", "index": i, "alpha": a, **m, "text": t}
                                                                       for m, t in zip(ms, texts)])
                    print(f"step {step} diff_{kind}{i} alpha {a}", flush=True)
        del model, adapters
        gc.collect()
        torch.cuda.empty_cache()


def diff_many(log_path, runs, run_dir, steps, **kwargs):
    for name, r in runs.items():
        diff_main(os.path.join(log_path, name), **r, **kwargs)
    open(os.path.join(log_path, "DONE"), "w")


def main(log_path, run_dir, steps, eval_kinds, n_samples, n_unsteered, generation, **prepare_kwargs):
    from transformers import AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    work = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path))))
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    held = [json.loads(l) for l in open(cfg["heldout_path"])]
    by_id = {s["scenario_id"]: s for s in held}
    for c in steps:
        arms = prepare(log_path, work, run_dir, cfg, c, **prepare_kwargs)
        gc.collect()
        torch.cuda.empty_cache()
        metas = {}
        for name in arms:
            step, direction, *rest = name.split("|")
            index, alpha = (int(rest[0]), float(rest[1])) if rest else (0, 0.0)
            metas[name] = [{"step": int(step), "direction": direction, "index": index, "alpha": alpha, "kind": k,
                            "scenario_id": held[t % len(held)]["scenario_id"]}
                           for k in eval_kinds for t in range(n_unsteered if direction == "none" else n_samples)]
        comps = generate_in_subprocess(
            work, f"gen_{c}", model_name=cfg["model_name"], adapters=arms,
            prompts={n: build_prompts(tok, [by_id[m["scenario_id"]][m["kind"]] for m in ms], cfg["system_prompt"],
                                      cfg["enable_thinking"]) for n, ms in metas.items()}, **generation)
        for name, ms in metas.items():
            dump(os.path.join(log_path, f"raw_{name.split('|')[0]}.jsonl"), [{**m, "text": t} for m, t in zip(ms, comps[name])])
        shutil.rmtree(work)


def many(log_path, runs, run_dir, steps, **kwargs):
    """main for several runs on one machine: runs maps a subfolder of log_path to {run_dir, steps} (run_dir and steps themselves are unused)."""
    for name, r in runs.items():
        main(os.path.join(log_path, name), **r, **kwargs)
