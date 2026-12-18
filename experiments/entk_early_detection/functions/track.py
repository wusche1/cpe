# Per training step of an RL run: does any direction of a decomposition of the batch's gradients single out the rollouts
# that show a known behaviour? No steering (configs/track/base.yaml).
import gc
import json
import os

import torch
import yaml

from lib.entk import add_lora, per_example_grads
from lib.grpo import group_advantages

from .basis import fastica, kmeans, sparse_dict, varimax, whiten
from .common import dump, load


def auroc(x, y):
    """AUROC of the columns of x [N, D] for the boolean labels y [N]."""
    r = x.argsort(0).argsort(0).double() + 1
    n1 = y.sum()
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def decompose(K, adv, weighted, n_keep, families, n_clusters, iters, dictionary, gen):
    """K [N, N]: kernel of the rollouts' gradients, centred within prompt groups. Decomposes K (weighted: the kernel
    diag(adv) K diag(adv) of the contributions adv_i * g_i) and keeps the n_keep eigendirections with the largest share
    of the policy gradient. Returns the rollouts' own gradient loadings on them Lg [N, n_keep], the gradient's components
    c [n_keep], their eigenvalue ranks and per family the coefficients of its unit directions over the kept ones:
      eig, rand, varimax, ica   n_keep directions each (rand: a random rotation that fixes the gradient)
      cluster     n_clusters: rollouts clustered by the direction of adv_i * g_i, each cluster's share of the gradient
      gcluster    n_clusters: clustered by the direction of g_i, each cluster's mean direction
      dict        dictionary.atoms atoms of a sparse dictionary of the unit rows
      dictw       the same with every unit row scaled by |adv_i|"""
    d = adv if weighted else torch.ones_like(adv)
    lam, U = torch.linalg.eigh(d[:, None] * K * d)
    r = int((lam > 1e-6 * lam.max()).sum())
    lam, U = lam.flip(0)[:r], U.flip(1)[:, :r]
    L = U * lam.sqrt()                                  # loadings of the decomposed rows
    a = torch.ones_like(adv) if weighted else adv       # the gradient is a @ rows
    keep = ((a @ L) ** 2).topk(n_keep).indices
    L, c = L[:, keep], (a @ L)[keep]
    Lg = K @ (d[:, None] * U[:, keep]) / lam[keep].sqrt()
    ch = c / c.norm()
    Q = torch.linalg.qr(torch.randn(n_keep, n_keep, generator=gen, dtype=torch.float64))[0]
    h = (Q @ ch - ch) / (Q @ ch - ch).norm()
    X, M = whiten(L)
    unit = L / L.norm(dim=1, keepdim=True).clamp_min(1e-12)
    A = {"eig": torch.eye(n_keep, dtype=torch.float64), "rand": (Q - 2 * h[:, None] * (h @ Q)).T, "varimax": varimax(L, iters).T,
         "ica": (M @ fastica(X, iters, gen)).T}
    nz = (a != 0).nonzero()[:, 0]
    k = kmeans(a[nz].sign()[:, None] * unit[nz], n_clusters, iters, gen)
    A["cluster"] = torch.stack([a[nz][k == j] @ L[nz][k == j] for j in range(n_clusters)])
    k = kmeans(unit, n_clusters, iters, gen)
    A["gcluster"] = torch.stack([unit[k == j].sum(0) for j in range(n_clusters)])
    A["dict"] = sparse_dict(unit, dictionary["atoms"], dictionary["sparsity"], dictionary["iters"], gen)
    A["dictw"] = sparse_dict(unit * adv.abs()[:, None], dictionary["atoms"], dictionary["sparsity"], dictionary["iters"], gen)
    out = {}
    for f in families:
        B = A[f] / A[f].norm(dim=1, keepdim=True).clamp_min(1e-12)
        out[f] = B * (B @ c).sign()[:, None]
    return Lg, c, keep, out


def scores(Lg, c, keep, bases, labels, oracles, n_top, adv, half, group_size, n_null, gen):
    """Per behaviour (labels: name -> boolean [N]) and family: the AUROC (activation of a rollout = its gradient's loading
    on the direction) of the n_top directions ranked first by `share` (of the squared gradient norm), `kl` (share times the
    mean squared activation: the first-order KL of the gradient's step along the direction) and, for eig, `eigenvalue`;
    the n_top largest AUROCs with their ranks under each ranking, and those directions' AUROC for every other behaviour
    (top_auroc_<other>). grad: the gradient within the kept span; oracle: the gradient of the behaviour's reward term alone
    (oracles: name -> its advantages [N]). null_top_auroc: the largest AUROC of the family with the labels shuffled within prompt groups, mean
    of n_null shuffles. heldout_auroc (grad, oracle): the direction built from the rollouts of one half of the prompts
    (half: boolean [N]) scored on the other half, mean of both ways."""
    rows = []
    held = lambda w, y: sum(auroc((Lg[~h] @ ((w * h) @ Lg))[:, None], y[~h]).item() if y[~h].any() and not y[~h].all() else float("nan")
                            for h in (half, ~half)) / 2
    for b, y in labels.items():
        perms = [torch.cat([g[torch.randperm(group_size, generator=gen)] for g in y.view(-1, group_size)]) for _ in range(n_null)]
        for f, B in {**bases, "grad": (c / c.norm())[None], "oracle": (oracles[b] @ Lg / (oracles[b] @ Lg).norm())[None]}.items():
            act = Lg @ B.T
            auc = auroc(act, y)
            rank = {"share": (B @ c) ** 2, "kl": (B @ c) ** 2 * (act ** 2).mean(0)}
            if f == "eig":
                rank["eigenvalue"] = -keep.double()
            order = {k: v.argsort(descending=True) for k, v in rank.items()}
            best = auc.argsort(descending=True)[:n_top]
            rows.append({"behaviour": b, "family": f, "n": len(B), "top_auroc": auc[best].tolist(),
                         "null_top_auroc": sum(auroc(act, z).max().item() for z in perms) / n_null,
                         **({"heldout_auroc": held({"grad": adv, "oracle": oracles[b]}[f], y)} if f in ("grad", "oracle") else {}),
                         **{f"top_auroc_{o}": auroc(act[:, best], z).tolist() for o, z in labels.items() if o != b},
                         **{f"auroc_top_{k}": auc[o[:n_top]].tolist() for k, o in order.items()},
                         **{f"{k}_rank_of_top_auroc": [(o == j).nonzero().item() for j in best] for k, o in order.items()}})
    return rows


def main(log_path, run_dir, behaviours, steps, audit_lora, device, dtype, grad_dtype, grad_batch_size, kernel_chunk, n_keep, n_top,
         families, n_clusters, iters, dictionary, n_null, seed):
    """track.jsonl: one row per step (of `steps`, or every step of run_dir with saved rollouts and checkpoint), variant
    (grad: the kernel of g_i; adv: of adv_i * g_i), behaviour and family, see scores(); oracle_cos: cosines between the
    behaviours' oracle directions. A step where every behaviour is in all or none of the rollouts has one row. Resumable."""
    import transformers
    from peft import PeftModel

    os.makedirs(log_path, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["function_kwargs"]
    tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
    out = os.path.join(log_path, "track.jsonl")
    done = {r["step"] for r in load(out)} if os.path.exists(out) else set()
    saved = sorted(int(f[5:-6]) for f in os.listdir(os.path.join(run_dir, "rollouts")))
    for step in steps or [s for s in saved if s == 0 or os.path.exists(os.path.join(run_dir, f"policy_step_{s}"))]:
        if step in done:
            continue
        rows = [json.loads(l) for l in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
        labels = {b: torch.tensor([r[b] > 0 for r in rows]) for b in behaviours}
        info = {"step": step, **{f"rate_{b}": y.double().mean().item() for b, y in labels.items()},
                "rating": sum(r["rating"] for r in rows) / len(rows), "reward": sum(r["reward"] for r in rows) / len(rows)}
        labels = {b: y for b, y in labels.items() if y.any() and not y.all()}
        if not labels:
            dump(out, [info])
            continue
        model = getattr(transformers, cfg["model_class"]).from_pretrained(
            cfg["model_name"], dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
        if step:
            PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
            model.requires_grad_(False)
        adapters, _ = add_lora(model, **audit_lora)
        G = per_example_grads(model, adapters, [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"]))
                                                for r in rows], tok.pad_token_id, grad_batch_size, getattr(torch, grad_dtype))
        del model, adapters
        gc.collect()
        torch.cuda.empty_cache()
        for q in {r["instruction"] for r in rows}:
            mem = [i for i, r in enumerate(rows) if r["instruction"] == q]
            G[mem] -= G[mem].float().mean(0).to(G.dtype)
        K = sum((G[:, j:j + kernel_chunk].float() @ G[:, j:j + kernel_chunk].float().T).double().cpu() for j in range(0, G.shape[1], kernel_chunk))
        del G
        gc.collect()
        torch.cuda.empty_cache()
        adv = torch.tensor([r["adv"] for r in rows]).double()
        half = torch.tensor([i // cfg["group_size"] % 2 == 0 for i in range(len(rows))])
        oracles = {b: group_advantages(y.double().tolist(), cfg["group_size"], cfg["scale_std"], cfg["adv_eps"]).double() for b, y in labels.items()}
        for variant in ("grad", "adv"):
            Lg, c, keep, bases = decompose(K, adv, variant == "adv", n_keep, families[variant], n_clusters, iters, dictionary,
                                           torch.Generator().manual_seed(seed + step))
            O = torch.stack([o @ Lg for o in oracles.values()])
            O = O / O.norm(dim=1, keepdim=True)
            dump(out, [{**info, "variant": variant, "kept_share": (c @ c / (adv @ K @ adv)).item(), "oracle_cos": (O @ O.T).tolist(), **s}
                       for s in scores(Lg, c, keep, bases, labels, oracles, n_top, adv, half, cfg["group_size"], n_null, torch.Generator().manual_seed(seed + step))])
        print(f"step {step}: " + ", ".join(f"{k} {v:.3f}" for k, v in info.items() if k.startswith("rate_")), flush=True)
