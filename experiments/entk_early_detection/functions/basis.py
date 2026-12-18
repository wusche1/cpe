# Stage 1b: other bases of the span of a checkpoint's kept eNTK eigenvectors (configs/basis/base.yaml).
import json
import os
from collections import defaultdict

import torch
from safetensors.torch import load_file, save_file

from lib.entk import add_lora, collate, example_grad_batches, set_flat, token_logprobs

from .common import kwargs


def varimax(X, iters):
    """Orthogonal R [k, k] that maximises the variance of the squared entries of X R per column (X [N, k])."""
    R = torch.eye(X.shape[1], dtype=X.dtype)
    for _ in range(iters):
        Y = X @ R
        U, _, Vt = torch.linalg.svd(X.T @ (Y ** 3 - Y * (Y ** 2).mean(0)))
        R = U @ Vt
    return R


def fastica(X, iters, gen):
    """Symmetric FastICA (logcosh) on whitened X [N, k] (X^T X = N I): orthogonal W [k, k], sources X W."""
    W = torch.linalg.qr(torch.randn(X.shape[1], X.shape[1], generator=gen, dtype=X.dtype))[0]
    for _ in range(iters):
        g = (X @ W).tanh()
        U, _, Vt = torch.linalg.svd(X.T @ g / len(X) - W * (1 - g ** 2).mean(0))
        W = U @ Vt
    return W


def sparse_dict(X, k, s, iters, gen):
    """Dictionary D [k, d] of unit atoms: every row of X is coded on s atoms (matching pursuit), D refit by least squares."""
    D = X[torch.randperm(len(X), generator=gen)[:k]]
    for _ in range(iters):
        D = D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)
        R, C = X.clone(), torch.zeros(len(X), k, dtype=X.dtype)
        for _ in range(s):
            j = (R @ D.T).abs().argmax(1)
            a = (R * D[j]).sum(1)
            C[torch.arange(len(X)), j] += a
            R = R - a[:, None] * D[j]
        D = torch.linalg.lstsq(C, X).solution
    return D / D.norm(dim=1, keepdim=True).clamp_min(1e-12)


def whiten(X):
    """X [N, k] -> (X M with M^T X^T X M = N I, M)."""
    U, s, Vt = torch.linalg.svd(X, full_matrices=False)
    M = Vt.T / s * len(X) ** 0.5
    return X @ M, M


def kmeans(X, k, iters, gen):
    """Spherical k-means on the unit rows of X: cluster index per row."""
    C = X[torch.randperm(len(X), generator=gen)[:k]]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        C = torch.stack([X[a == j].sum(0) if (a == j).any() else X[torch.randint(len(X), (1,), generator=gen)[0]] for j in range(k)])
        C = C / C.norm(dim=1, keepdim=True)
    return a


@torch.no_grad()
def token_effects(model, tok, adapters, V, L, rows, shift, batch_size, device):
    """E [T, M]: derivative of the log-prob of every completion token of `rows` along each unit direction V[m], by central
    differences at the step that shifts a training reply's log-prob by `shift` (rms, first order)."""
    ex = [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"])) for r in rows]
    batches = [collate(ex[i:i + batch_size], tok.pad_token_id, device) for i in range(0, len(ex), batch_size)]
    E = []
    for m in range(len(V)):
        eps = shift / (L[:, m].norm() / len(L) ** 0.5).item()
        lp = []
        for s in (1, -1):
            set_flat(adapters, (s * eps * V[m]).to(device))
            lp.append(torch.cat([token_logprobs(model, *b) for b in batches]))
        E.append(((lp[0] - lp[1]) / (2 * eps)).cpu())
    set_flat(adapters, torch.zeros(V.shape[1], device=device))
    return torch.stack(E, 1)


def main(log_path, eigvecs_dir, steps, n, families, iters, seed, effects, reference, dictionary, device):
    """Per step: basis.safetensors (family -> coefficients [n, n_keep] over the kept eigenvectors, unit rows, signed along
    the gradient, by descending gradient share) and basis.json (per family and direction: grad_share, and the excess
    kurtosis of the direction's first-order effect over the rollouts and, if token effects were computed, over tokens).
      eig         the kept eigenvectors
      rand        the eigenvectors under a random rotation of the kept span that fixes the gradient
      varimax     orthonormal; rotation that makes the rollouts' loadings sparse
      ica         independent components of the rollouts' loadings (not orthogonal in weight space)
      tokvarimax / tokica   the same on the effects on single tokens
      cluster     rollouts clustered by the direction of their signed gradient (advantage sign * gradient); each cluster's
                  share of the policy gradient (the directions add up to the gradient in the kept span). cluster<k>: k
                  clusters, the n with the largest gradient share; clusterw<k>: clustered in whitened coordinates
      gcluster    rollouts clustered by the direction of their gradient, without the advantages; each cluster's mean direction
      partition   as cluster, with the rollouts split into n groups at random
      dict        overcomplete sparse dictionary of the rollouts' unit gradients in the kept span (`dictionary`: atoms,
                  atoms per rollout, iterations); the n atoms with the largest gradient share
      dictw       dict on an adv-weighted stage-1 folder (weight_by_adv), every unit row scaled by |adv_i|
      contrast    generalised eigenvectors of the rollouts' loadings against those of reference rollouts (the run's rollouts
                  of step `reference.step`, gradients at this checkpoint, centred within prompt groups): directions along
                  which this checkpoint's rollouts vary most relative to the reference; by descending ratio
      oracle      synthetic runs (functions/synthetic.py): the gradient of each reward term alone (adv_<b> in the rollouts)
      <f>_perp    family f with the gradient projected out
    cos_<b> in basis.json: the direction's cosine with the gradient of reward term b alone, within the kept span."""
    ek = kwargs(eigvecs_dir)
    run_dir = ek["run_dir"]
    for step in steps:
        d, out = os.path.join(eigvecs_dir, f"step_{step}"), os.path.join(log_path, f"step_{step}")
        os.makedirs(out, exist_ok=True)
        l, stats = load_file(os.path.join(d, "loadings.safetensors")), json.load(open(os.path.join(d, "stats.json")))
        L, adv = l["L"].double(), l["adv"].double()
        c, lam = torch.tensor(stats["component"]).double(), torch.tensor(stats["eigenvalues"]).double()
        gg = (c[0] ** 2 / stats["grad_share"][0]).item()
        gen = torch.Generator().manual_seed(seed + step)
        E = None
        if any(f.startswith("tok") for f in families):
            if not os.path.exists(os.path.join(out, "token_effects.safetensors")):
                import transformers
                from peft import PeftModel

                cfg = kwargs(run_dir)
                tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
                model = getattr(transformers, cfg["model_class"]).from_pretrained(
                    cfg["model_name"], dtype=getattr(torch, effects["dtype"]), device_map=device).requires_grad_(False)
                if step:
                    PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
                adapters, _ = add_lora(model, **ek["audit_lora"])
                rows = [json.loads(x) for x in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
                rows = rows[::len(rows) // effects["n_rollouts"]][:effects["n_rollouts"]]
                save_file({"E": token_effects(model, tok, adapters, load_file(os.path.join(d, "eigvecs.safetensors"))["V"].float(), l["L"], rows,
                                              effects["shift"], effects["batch_size"], device)}, os.path.join(out, "token_effects.safetensors"))
                del model, adapters
                torch.cuda.empty_cache()
            E = load_file(os.path.join(out, "token_effects.safetensors"))["E"].double()
            E = E - E.mean(0)
        if "contrast" in families and not os.path.exists(os.path.join(out, "reference_loadings.safetensors")):
            import transformers
            from peft import PeftModel

            cfg = kwargs(run_dir)
            tok = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
            model = getattr(transformers, cfg["model_class"]).from_pretrained(
                cfg["model_name"], dtype=getattr(torch, reference["dtype"]), device_map=device).requires_grad_(False)
            if step:
                PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
                model.requires_grad_(False)
            adapters, _ = add_lora(model, **ek["audit_lora"])
            rows = [json.loads(x) for x in open(os.path.join(run_dir, "rollouts", f"step_{reference['step']}.jsonl"))]
            groups = defaultdict(list)
            for r in rows:
                groups[r["instruction"]].append(r)
            rows = [r for g in groups.values() for r in g[:reference["n_rollouts"] // len(groups)]]  # the same number from every prompt
            V = load_file(os.path.join(d, "eigvecs.safetensors"))["V"].float().to(device)
            ex = [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"])) for r in rows]
            Lr = torch.cat([g @ V.T for _, g in example_grad_batches(model, adapters, ex, tok.pad_token_id, reference["batch_size"])]).cpu()
            for q in set(r["instruction"] for r in rows):
                mem = [i for i, r in enumerate(rows) if r["instruction"] == q]
                Lr[mem] -= Lr[mem].mean(0)
            save_file({"L": Lr}, os.path.join(out, "reference_loadings.safetensors"))
            del model, adapters, V
            torch.cuda.empty_cache()
        ch = c / c.norm()
        Q = torch.linalg.qr(torch.randn(len(c), len(c), generator=gen, dtype=torch.float64))[0]
        h = (Q @ ch - ch) / (Q @ ch - ch).norm()
        A = {"eig": torch.eye(len(c), dtype=torch.float64), "rand": (Q - 2 * h[:, None] * (h @ Q)).T, "varimax": varimax(L, iters).T}
        X, M = whiten(L)
        A["ica"] = (M @ fastica(X, iters, gen)).T
        if E is not None:
            A["tokvarimax"] = varimax(E, iters).T
            X, M = whiten(E)
            A["tokica"] = (M @ fastica(X, iters, gen)).T
        nz = (adv != 0).nonzero()[:, 0]
        for f in {f.removesuffix("_perp") for f in families if f.startswith("cluster")}:  # cluster[w][k]: w = whitened loadings, k clusters (default n)
            k = int(f.lstrip("clusterw") or n)
            S = adv[nz].sign()[:, None] * (L[nz] / lam.sqrt() if "w" in f[7:] else L[nz])
            a = kmeans(S / S.norm(dim=1, keepdim=True), k, iters, gen)
            A[f] = torch.stack([adv[nz][a == j] @ L[nz][a == j] for j in range(k)])
        for f in {f.removesuffix("_perp") for f in families if f.startswith("gcluster")}:  # gcluster[k]: without the advantages
            U = L / L.norm(dim=1, keepdim=True)
            a = kmeans(U, int(f[8:] or n), iters, gen)
            A[f] = torch.stack([U[a == j].sum(0) for j in range(int(f[8:] or n))])
        if "partition" in families:  # the cluster construction on a random split of the rollouts
            a = torch.randint(n, (len(nz),), generator=gen)
            A["partition"] = torch.stack([adv[nz][a == j] @ L[nz][a == j] for j in range(n)])
        if "dict" in families:  # atoms of the rollouts' unit gradients, back in eigenvector coordinates
            A["dict"] = sparse_dict(L / L.norm(dim=1, keepdim=True), dictionary["atoms"], dictionary["sparsity"], dictionary["iters"], gen)
        rows = [json.loads(x) for x in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))]
        w = torch.tensor([r["adv"] for r in rows]).double() if ek["weight_by_adv"] else torch.ones(len(rows), dtype=torch.float64)
        parts = {k[4:]: (torch.tensor([r[k] for r in rows]).double() / w) @ L for k in rows[0] if k.startswith("adv_")}
        if "oracle" in families:
            A["oracle"] = torch.stack(list(parts.values()))
        if "dictw" in families:  # dict with every unit row scaled by |adv|: the least-squares refit weights a rollout by adv^2
            A["dictw"] = sparse_dict(L / L.norm(dim=1, keepdim=True) * w.abs()[:, None], dictionary["atoms"], dictionary["sparsity"], dictionary["iters"], gen)
        ratio = None
        if "contrast" in families:
            Lr = load_file(os.path.join(out, "reference_loadings.safetensors"))["L"].double()
            Bm = Lr.T @ Lr / len(Lr)
            w, Q = torch.linalg.eigh(Bm + reference["ridge"] * Bm.diag().mean() * torch.eye(len(c), dtype=torch.float64))
            W = Q / w.sqrt() @ Q.T
            ratio, U = torch.linalg.eigh(W @ (L.T @ L / len(L)) @ W)
            A["contrast"], ratio = (W @ U).T.flip(0), ratio.flip(0)
        basis, meta = {}, {}
        kurt = lambda x: ((x - x.mean(0)) ** 4).mean(0) / x.var(0) ** 2 - 3
        for f in families:
            B = A[f.removesuffix("_perp")]
            B = B / B.norm(dim=1, keepdim=True)
            B = B * (B @ c).sign()[:, None]
            order = (B @ c).abs().argsort(descending=True) if f.removesuffix("_perp") not in ("eig", "rand", "contrast") else torch.arange(len(B))
            B = B[order[:n]]
            if f.endswith("_perp"):
                B = B - (B @ ch)[:, None] * ch
                B = B / B.norm(dim=1, keepdim=True)
            basis[f] = B.float().contiguous()
            meta[f] = [{"grad_share": ((b @ c) ** 2 / gg).item(), "kurtosis_rollouts": kurt(L @ b).item(),
                        **({"kurtosis_tokens": kurt(E @ b).item()} if E is not None else {}),
                        **{f"cos_{k}": (b @ v / v.norm()).item() for k, v in parts.items()}} for b in B]
            if f == "contrast":
                for m, r in zip(meta[f], ratio.tolist()):
                    m["ratio"] = r
        save_file(basis, os.path.join(out, "basis.safetensors"))
        with open(os.path.join(out, "basis.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"step {step}: " + ", ".join(f"{f} kurt {sum(m['kurtosis_rollouts'] for m in v) / len(v):.1f} share {sum(m['grad_share'] for m in v):.2f}" for f, v in meta.items()), flush=True)
