# eNTK core, ported from github.com/wusche1/Ablating_EM_via_eNTK (lib/em.py): LoRA-FA adapters (A frozen random,
# B trainable, zero at init), per-example gradients wrt all B's from one backward pass, eNTK eigendirections in
# weight space, flat get/set of the trainable weights (steering = set_flat(w + alpha * direction)). For RL runs: the
# kernel of group-centred rollout gradients, the z-score of the policy gradient along its eigendirections, PEFT export
# of a steered checkpoint and diff sampling.
import json
import os
import random

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


class LoRA(nn.Module):
    def __init__(self, base, r, scale, generator):
        super().__init__()
        self.base, self.scale, self.capture, self.half = base, scale, False, False
        A = torch.randn(r, base.in_features, generator=generator) / base.in_features ** 0.5
        self.register_buffer("A", A.to(base.weight.device, base.weight.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        h = x @ self.A.T.to(x.dtype)
        z = (h.float() @ self.B.T * self.scale).to(x.dtype)
        if self.half:  # diff sampling: the second half of the batch runs unsteered
            z[len(z) // 2:] = 0
        if self.capture and z.requires_grad:
            self.h = h.detach()
            z.register_hook(lambda g: setattr(self, "g", g))
        return self.base(x) + z

    def example_grads(self, b):
        g = self.g.float().reshape(b, -1, self.g.shape[-1]) * self.scale
        h = self.h.float().reshape(b, -1, self.h.shape[-1])
        self.h, self.g = None, None
        return torch.einsum("btd,btr->bdr", g, h).flatten(1)


def decoder_layers(model):
    return model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers


def add_lora(model, layers, modules, r, scale, seed):
    """modules: paths inside a decoder block, e.g. mlp.down_proj. Returns (adapters, names); names are the full
    module paths (for a PEFT export)."""
    g = torch.Generator().manual_seed(seed)
    blocks = decoder_layers(model)
    prefix = next(n for n, m in model.named_modules() if m is blocks)
    adapters, names = [], []
    for l in layers:
        for path in modules:
            parent = blocks[l].get_submodule(path.rpartition(".")[0])
            leaf = path.rpartition(".")[2]
            ad = LoRA(getattr(parent, leaf), r, scale, g)
            setattr(parent, leaf, ad)
            adapters.append(ad)
            names.append(f"{prefix}.{l}.{path}")
    return adapters, names


def get_flat(adapters):
    return torch.cat([a.B.detach().flatten() for a in adapters])


def set_flat(adapters, v):
    i = 0
    for a in adapters:
        a.B.data.copy_(v[i:i + a.B.numel()].view_as(a.B))
        i += a.B.numel()


def write_peft(d, names, adapters, flat):
    """PEFT LoRA adapter dir (vLLM-loadable) holding the frozen A's and the flat B's `flat`."""
    os.makedirs(d, exist_ok=True)
    r = adapters[0].A.shape[0]
    with open(os.path.join(d, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "r": r, "lora_alpha": adapters[0].scale * r, "bias": "none",
                   "target_modules": sorted({n.split(".")[-1] for n in names})}, f)
    sd, i = {}, 0
    for n, a in zip(names, adapters):
        sd[f"base_model.model.{n}.lora_A.weight"] = a.A.detach().float().cpu().contiguous()
        sd[f"base_model.model.{n}.lora_B.weight"] = flat[i:i + a.B.numel()].view_as(a.B).float().cpu().contiguous()
        i += a.B.numel()
    save_file(sd, os.path.join(d, "adapter_model.safetensors"))
    return d


def encode(tok, chats, max_len, enable_thinking):
    """(token ids, completion mask) per chat; the completion is the last (assistant) message plus end of turn."""
    out = []
    for m in chats:
        p = tok.apply_chat_template(m[:-1], add_generation_prompt=True, tokenize=False, enable_thinking=enable_thinking)
        full = tok.apply_chat_template(m, tokenize=False, enable_thinking=enable_thinking)
        c = m[-1]["content"].strip()
        eot = full[full.rindex(c) + len(c):].split("\n")[0]
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        a_ids = tok(c + eot, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[:max_len]
        out.append((ids, [0] * len(p_ids) + [1] * (len(ids) - len(p_ids))))
    return out


def collate(batch, pad_id, device):
    T = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), T), pad_id)
    mask = torch.zeros(len(batch), T)
    att = torch.zeros(len(batch), T, dtype=torch.long)
    for j, (i, m) in enumerate(batch):
        ids[j, :len(i)], mask[j, :len(m)], att[j, :len(i)] = torch.tensor(i), torch.tensor(m, dtype=torch.float), 1
    return ids.to(device), mask.to(device), att.to(device)


def token_logprobs(model, ids, mask, att):
    """log p(token | prefix) of every completion token, row by row: [number of completion tokens]. The output head runs
    on completion tokens only."""
    m = mask[:, 1:] > 0
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    return torch.gather(model.lm_head(h[m]).float().log_softmax(-1), 1, ids[:, 1:][m][:, None])[:, 0]


def completion_logprob(model, ids, mask, att):
    """Sum over completion tokens of log p(token | prefix): [B]."""
    return torch.zeros(len(ids), device=ids.device).index_add(0, (mask[:, 1:] > 0).nonzero()[:, 0], token_logprobs(model, ids, mask, att))


def example_grad_batches(model, adapters, examples, pad_id, batch_size):
    """Yields (first row, gradients [b, P] fp32 of each example's summed completion log-prob wrt all adapter B's)."""
    for a in adapters:
        a.capture = True
        a.B.requires_grad_(True)
    for i in range(0, len(examples), batch_size):
        ids, mask, att = collate(examples[i:i + batch_size], pad_id, adapters[0].B.device)
        completion_logprob(model, ids, mask, att).sum().backward()
        g = torch.cat([a.example_grads(len(ids)) for a in adapters], 1)
        for a in adapters:
            a.B.grad = None
        yield i, g
    for a in adapters:
        a.capture = False
        a.B.requires_grad_(False)


def per_example_grads(model, adapters, examples, pad_id, batch_size, dtype):
    """Gradient of each example's summed completion log-prob wrt all adapter B's: [N, P] of `dtype` on the model device."""
    G = torch.empty(len(examples), sum(a.B.numel() for a in adapters), dtype=dtype, device=adapters[0].B.device)
    for i, g in example_grad_batches(model, adapters, examples, pad_id, batch_size):
        G[i:i + len(g)] = g
    return G


def count_sketch(P, k, seed, device):
    """CountSketch of R^P to R^k (every coordinate goes to one random bucket with a random sign; inner products are
    preserved in expectation): a function of x [..., P]."""
    gen = torch.Generator().manual_seed(seed)
    idx, sign = torch.randint(k, (P,), generator=gen).to(device), (torch.randint(2, (P,), generator=gen) * 2 - 1).float().to(device)
    return lambda x: torch.zeros(*x.shape[:-1], k, device=x.device).index_add_(-1, idx, x.float() * sign)


def group_kernel(G, members, chunk):
    """Centres G [N, P] within the groups `members` (lists of row indices) in place and decomposes the kernel G G^T,
    `chunk` columns at a time. For the R <= N - len(members) directions with a non-zero eigenvalue:
    the eigenvalues lam [R] (descending) and the rollouts' loadings L = G V^T [N, R] on the unit eigendirections V."""
    for mem in members:
        G[mem] -= G[mem].float().mean(0).to(G.dtype)
    K = sum((G[:, j:j + chunk].float() @ G[:, j:j + chunk].float().T).double().cpu() for j in range(0, G.shape[1], chunk))
    lam, U = torch.linalg.eigh(K)
    r = min(len(K) - len(members), int((lam > 1e-6 * lam.max()).sum()))
    lam, U = lam.flip(0)[:r].float().to(G.device), U.flip(1)[:, :r].float().to(G.device)
    return lam, U * lam.sqrt()


def eigendirections(G, L, lam, chunk):
    """Unit eigendirections V [M, P] (fp32) of the centred G [N, P] from their loadings L [N, M] and eigenvalues lam [M]."""
    return torch.cat([L.T @ G[:, j:j + chunk].float() for j in range(0, G.shape[1], chunk)], 1) / lam[:, None]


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


def combined_adapter(d, ckpt_dir, lora, scale, flat):
    """PEFT dir (scaling 1) holding the checkpoint's LoRA, if any, next to the audit LoRA-FA with B = flat.
    lora: (module name, A [r, in]) per audit adapter, in the order of the flat B."""
    parts = {}
    if ckpt_dir:
        c = json.load(open(os.path.join(ckpt_dir, "adapter_config.json")))
        sd = load_file(os.path.join(ckpt_dir, "adapter_model.safetensors"))
        for k in sd:
            if k.endswith("lora_A.weight"):
                parts[k[:-len(".lora_A.weight")]] = [(sd[k].float(), sd[k.replace("lora_A", "lora_B")].float() * c["lora_alpha"] / c["r"])]
    i, n = 0, len(flat) // len(lora)
    for name, A in lora:
        parts.setdefault(f"base_model.model.{name}", []).append((A.float(), flat[i:i + n].view(-1, len(A)).float().cpu() * scale))
        i += n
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


@torch.no_grad()
def steer_kl(model, adapters, batches, beta):
    """Mean over the completion tokens of `batches` (collate output) of KL(unsteered || steered) between the next-token
    distributions without and with the audit adapter; steered logits are l_s + beta (l_s - l_u) (beta 0: plain weights)."""
    for a in adapters:
        a.half = True
    tot, n = 0.0, 0
    for ids, mask, att in batches:
        m = mask[:, 1:] > 0
        h = model.model(input_ids=ids.repeat(2, 1), attention_mask=att.repeat(2, 1), use_cache=False).last_hidden_state[:, :-1]
        ls, lu = (model.lm_head(x[m]).float() for x in (h[:len(ids)], h[len(ids):]))
        ls, lu = (ls + beta * (ls - lu)).log_softmax(-1), lu.log_softmax(-1)
        tot += (lu.exp() * (lu - ls)).sum().item()
        n += int(m.sum())
    for a in adapters:
        a.half = False
    return tot / n


@torch.no_grad()
def diff_sample(model, tok, adapters, prompts, beta, plausibility, max_new_tokens, temperature, batch_size):
    """Samples from logits l_s + beta * (l_s - l_u): l_s with the audit adapter, l_u without (two halves of one batch).
    Tokens whose probability under l_s is below `plausibility` times that of its most likely token are excluded."""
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
            r = model.model(input_ids=ids, attention_mask=att, past_key_values=past, use_cache=True)
            past, l = r.past_key_values, model.lm_head(r.last_hidden_state[:, -1]).float()
            p = l[:n].softmax(-1)
            q = (l[:n] + beta * (l[:n] - l[n:])).masked_fill(p < plausibility * p.max(-1, keepdim=True).values, -torch.inf)
            t = torch.multinomial((q / temperature).softmax(-1), 1)[:, 0]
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


def entk_eigvecs(G, center, normalize):
    """Per-example gradients G [N, P] -> eigen-decomposition of the kernel G G^T (rows optionally unit-normalised,
    kernel optionally centred) -> unit weight-space directions V [P, M] (descending eigenvalue) and eigenvalues [M]."""
    if normalize:
        G = G / G.norm(dim=1, keepdim=True)
    K = (G @ G.T).double()
    if center:
        H = torch.eye(len(G), device=G.device, dtype=torch.float64) - 1.0 / len(G)
        K = H @ K @ H
    lam, U = torch.linalg.eigh(K.cpu())
    lam, U = lam.flip(0).to(G.device), U.flip(1).to(G.device)
    keep = lam > 1e-6 * lam.max()
    V = G.T @ U[:, keep].float()
    return V / V.norm(dim=0, keepdim=True), lam[keep].float()


def sft(model, adapters, examples, pad_id, lr, steps, batch_size, grad_accum, warmup_steps, seed, callback):
    """AdamW on the adapter B's, mean token NLL of the completions, linear warmup then linear decay; callback(step)
    after every step. Batches are drawn in a seeded shuffled order (cycled when the data runs out); returns that order (flat row indices)."""
    params = [a.B for a in adapters]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup_steps, max(0.0, (steps - s) / max(1, steps - warmup_steps))))
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    for step in range(steps):
        for j in range(grad_accum):
            o = (step * grad_accum + j) * batch_size
            ids, mask, att = collate([examples[order[k % len(order)]] for k in range(o, o + batch_size)], pad_id, params[0].device)
            (-(completion_logprob(model, ids, mask, att).sum() / mask[:, 1:].sum()) / grad_accum).backward()
        opt.step()
        sched.step()
        opt.zero_grad()
        callback(step + 1)
    for p in params:
        p.requires_grad_(False)
    return order


@torch.no_grad()
def generate(model, tok, chats, max_new_tokens, temperature, batch_size, seed, enable_thinking):
    """One sampled answer per chat (list of messages ending in a user turn)."""
    torch.manual_seed(seed)
    tok.padding_side = "left"
    out = []
    for i in range(0, len(chats), batch_size):
        enc = tok.apply_chat_template(chats[i:i + batch_size], add_generation_prompt=True, return_tensors="pt",
                                      padding=True, return_dict=True, enable_thinking=enable_thinking).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=1.0,
                             top_k=0, pad_token_id=tok.pad_token_id)
        out += [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True) for g in gen]
    return out
