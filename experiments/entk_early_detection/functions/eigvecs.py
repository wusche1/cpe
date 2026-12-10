# Stage 1: eNTK eigenvectors of an RL run's checkpoints and their score against the advantages (configs/eigvecs_base.yaml).
import gc
import json
import os

import torch
import yaml
from safetensors.torch import save_file

from lib.entk import add_lora, group_kernel, per_example_grads, permute_within, significance


def main(log_path, run_dir, steps, pool, audit_lora, device, dtype, grad_dtype, grad_batch_size, kernel_chunk, n_keep,
         n_null, seed):
    import transformers
    from peft import PeftModel

    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
    for step in steps:
        out = os.path.join(log_path, f"step_{step}")
        if os.path.exists(os.path.join(out, "stats.json")):
            continue
        os.makedirs(out, exist_ok=True)
        model = getattr(transformers, cfg["model_class"]).from_pretrained(
            cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
        if step:
            PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
            model.requires_grad_(False)
        adapters, names = add_lora(model, **audit_lora)
        save_file({n: a.A.float().cpu() for n, a in zip(names, adapters)}, os.path.join(log_path, "audit_lora.safetensors"))
        with open(os.path.join(log_path, "audit_lora.json"), "w") as f:
            json.dump(names, f)
        rows = [(t, json.loads(l)) for t in range(max(0, step - pool + 1), step + 1)
                for l in open(os.path.join(run_dir, "rollouts", f"step_{t}.jsonl"))]
        G = per_example_grads(model, adapters, [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"]))
                                                for _, r in rows], tok.pad_token_id, grad_batch_size, getattr(torch, grad_dtype))
        del model, adapters
        gc.collect()
        torch.cuda.empty_cache()
        keys = [(t, r["instruction"]) for t, r in rows]
        group = torch.tensor([sorted(set(keys)).index(k) for k in keys])
        members = [(group == q).nonzero()[:, 0].tolist() for q in range(int(group.max()) + 1)]
        adv = torch.tensor([r["adv"] for _, r in rows], device=G.device)
        V, lam, L, trace = group_kernel(G, members, n_keep, kernel_chunk)
        cols = range(0, G.shape[1], kernel_chunk)
        g = torch.cat([adv @ G[:, j:j + kernel_chunk].float() for j in cols])
        grad_loadings = sum(G[:, j:j + kernel_chunk].float() @ g[j:j + kernel_chunk] for j in cols) / g.norm()
        c, z = significance(L, adv, members)
        gen = torch.Generator().manual_seed(seed + step)
        null = sorted(significance(L, permute_within(adv, members, gen), members)[1].abs().max().item() for _ in range(n_null))
        save_file({"V": V.half().cpu(), "grad": (g / g.norm()).half().cpu()}, os.path.join(out, "eigvecs.safetensors"))
        save_file({"L": L.contiguous().cpu(), "adv": adv.cpu(), "group": group, "grad_loadings": grad_loadings.cpu()}, os.path.join(out, "loadings.safetensors"))
        with open(os.path.join(out, "stats.json"), "w") as f:
            json.dump({"step": step, "n_rollouts": len(rows), "rollout_steps": [t for t, _ in rows], "grad_norm": g.norm().item(),
                       "eigenvalues": lam.tolist(), "trace_share": lam.sum().item() / trace, "component": c.tolist(), "z": z.tolist(),
                       "grad_share": (c ** 2 / (g @ g)).tolist(), "adv_share": (c ** 2 / (lam * (adv @ adv))).tolist(),
                       "null_max_abs_z": null}, f)
        print(f"step {step}: {len(rows)} rollouts, max |z| {z.abs().max().item():.1f}, null 95% {null[int(0.95 * n_null) - 1]:.1f}", flush=True)
        del G, V
        gc.collect()
        torch.cuda.empty_cache()
