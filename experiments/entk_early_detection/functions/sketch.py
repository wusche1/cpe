# Stage 1 with sketched gradients (configs/sketch/base.yaml): the kernel from random projections of the per-example
# gradients, so that many more rows (single tokens) fit; the weight-space eigenvectors from a second pass.
import gc
import json
import os

import torch
import yaml
from safetensors.torch import save_file

from lib.entk import add_lora, count_sketch, example_grad_batches, group_kernel


def eig(Gs, n):
    """Top-n eigenvalues of Gs Gs^T and the rows' loadings [N, n] on the unit eigendirections, from the smaller Gram matrix."""
    Gs = Gs.double()
    if Gs.shape[0] <= Gs.shape[1]:
        lam, U = torch.linalg.eigh(Gs @ Gs.T)
        lam, U = lam.flip(0)[:n], U.flip(1)[:, :n]
        return lam.float().cpu(), (U * lam.sqrt()).float().cpu()
    lam, R = torch.linalg.eigh(Gs.T @ Gs)
    return lam.flip(0)[:n].float().cpu(), (Gs @ R.flip(1)[:, :n]).float().cpu()


def main(log_path, run_dir, steps, tokens_per_rollout, sketch_dim, check_dims, n_candidates, n_keep, audit_lora, device, dtype, grad_batch_size,
         kernel_chunk, seed):
    import transformers
    from peft import PeftModel

    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
    for step in steps:
        out = os.path.join(log_path, f"step_{step}")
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
        P = sum(a.B.numel() for a in adapters)
        full = [json.loads(l) for l in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
        ex = lambda rows: [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + r["target"]) for r in rows]
        whole = [{**r, "target": [1] * len(r["completion_ids"])} for r in full]
        keys = [r["instruction"] for r in full]
        members = [[i for i, k in enumerate(keys) if k == q] for q in sorted(set(keys))]
        adv = torch.tensor([r["adv"] for r in full], device=device)
        if check_dims:  # how well do sketches of the rollout gradients reproduce the exact kernel?
            G = torch.empty(len(whole), P, dtype=torch.float16, device=device)
            for i, g in example_grad_batches(model, adapters, ex(whole), tok.pad_token_id, grad_batch_size):
                G[i:i + len(g)] = g
            del model, adapters
            gc.collect()
            torch.cuda.empty_cache()
            lam, L = group_kernel(G, members, kernel_chunk)
            lam, L, a = lam.cpu(), L.cpu(), adv.cpu()
            share = lambda L: ((a @ L) ** 2).topk(n_keep)
            U, gg = L / lam.sqrt(), sum(((adv @ G[:, j:j + kernel_chunk].float()) ** 2).sum().item() for j in range(0, P, kernel_chunk))
            K = (L @ L.T).double()
            res = []
            for k in check_dims:
                Gs = sum(count_sketch(min(kernel_chunk, P - j), k, seed + 1 + j, device)(G[:, j:j + kernel_chunk]) for j in range(0, P, kernel_chunk))
                lam_s, L_s = eig(Gs, len(lam))
                U_s = L_s / lam_s.sqrt()
                ov = lambda A, B: ((A.T @ B) ** 2).sum().item() / A.shape[1]
                res.append({"sketch_dim": k, "kernel_rel_error": ((Gs.double() @ Gs.double().T).cpu() - K).norm().item() / K.norm().item(),
                            "eigenvalue_rel_error_top64": ((lam_s[:64] - lam[:64]).abs() / lam[:64]).max().item(),
                            **{f"subspace_overlap_top{m}": ov(U[:, :m], U_s[:, :m]) for m in (4, 16, 64, 256)},
                            "kept_overlap": ov(U[:, share(L).indices], U_s[:, share(L_s).indices]),
                            "kept_grad_share_exact": share(L).values.sum().item() / gg, "kept_grad_share_sketch": share(L_s).values.sum().item() / gg,
                            "top12_grad_share_exact": share(L).values[:12].sum().item() / gg, "top12_grad_share_sketch": share(L_s).values[:12].sum().item() / gg})
                print(res[-1], flush=True)
                del Gs
            with open(os.path.join(out, "check.json"), "w") as f:
                json.dump(res, f)
            del G
            gc.collect()
            torch.cuda.empty_cache()
            continue
        sk = count_sketch(P, sketch_dim, seed, device)
        g = torch.zeros(P, device=device)
        for i, b in example_grad_batches(model, adapters, ex(whole), tok.pad_token_id, grad_batch_size):
            g += adv[i:i + len(b)] @ b
        gen = torch.Generator().manual_seed(seed + step)
        pos = [torch.randperm(len(r["completion_ids"]), generator=gen)[:tokens_per_rollout].tolist() for r in full]
        rows = [{**r, "completion_ids": r["completion_ids"][:p + 1], "target": [0] * p + [1], "adv": r["adv"] * len(r["completion_ids"]) / len(ps)}
                for r, ps in zip(full, pos) for p in ps]
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["completion_ids"]) + len(rows[i]["prompt_ids"]))
        rows = [rows[i] for i in order]
        Gs = torch.empty(len(rows), sketch_dim, device=device)
        for i, b in example_grad_batches(model, adapters, ex(rows), tok.pad_token_id, grad_batch_size):
            Gs[i:i + len(b)] = sk(b)
        lam, L = eig(Gs, n_candidates)
        gs = sk(g)
        keep = ((gs.cpu() @ (Gs.T.cpu() @ L)) ** 2 / lam ** 3).topk(n_keep).indices  # c_m = g . v_m with v_m = G^T L_m / lam_m
        lam, L = lam[keep].to(device), L[:, keep].to(device)
        V = torch.zeros(n_keep, P, device=device)
        for i, b in example_grad_batches(model, adapters, ex(rows), tok.pad_token_id, grad_batch_size):
            V += (L[i:i + len(b)] / lam).T @ b
        del model, adapters
        norm = V.norm(dim=1)
        V = V / norm[:, None]
        c = V @ g
        o = c.abs().argsort(descending=True)
        V, c, lam, L, norm = V[o], c[o], lam[o], L[:, o], norm[o]
        save_file({"V": V.half().cpu(), "grad": (g / g.norm()).half().cpu()}, os.path.join(out, "eigvecs.safetensors"))
        save_file({"L": L.contiguous().cpu(), "adv": torch.tensor([r["adv"] for r in rows]), "group": torch.zeros(len(rows), dtype=torch.long),
                   "grad_loadings": (Gs @ gs / g.norm()).cpu()}, os.path.join(out, "loadings.safetensors"))
        with open(os.path.join(out, "stats.json"), "w") as f:
            json.dump({"step": step, "n_rows": len(rows), "grad_norm": g.norm().item(), "eigenvalues": lam.tolist(), "component": c.tolist(),
                       "grad_share": (c ** 2 / (g @ g)).tolist(), "z": [0.0] * n_keep, "null_max_abs_z": [1.0e9], "v_norm": norm.tolist()}, f)
        print(f"step {step}: {len(rows)} rows, kept share of gradient {(c ** 2).sum().item() / (g @ g).item():.3f}, top-12 {(c[:12] ** 2).sum().item() / (g @ g).item():.3f}, "
              f"norm of the weight-space eigenvectors before normalising {norm.min().item():.3f}-{norm.max().item():.3f}", flush=True)
        del Gs, V
        gc.collect()
        torch.cuda.empty_cache()
