# eNTK core, ported from github.com/wusche1/Ablating_EM_via_eNTK (lib/em.py): LoRA-FA adapters (A frozen random,
# B trainable, zero at init), per-example gradients wrt all B's from one backward pass, eNTK eigendirections in
# weight space, flat get/set of the trainable weights (steering = set_flat(w + alpha * direction)).
import json
import os
import random

import torch
import torch.nn as nn
from safetensors.torch import save_file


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


def completion_logprob(model, ids, mask, att):
    """Sum over completion tokens of log p(token | prefix): [B]. The output head runs on completion tokens only."""
    m = mask[:, 1:] > 0
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    lp = torch.gather(model.lm_head(h[m]).float().log_softmax(-1), 1, ids[:, 1:][m][:, None])[:, 0]
    return torch.zeros(len(ids), device=ids.device).index_add(0, m.nonzero()[:, 0], lp)


def per_example_grads(model, adapters, examples, pad_id, batch_size):
    """Gradient of each example's summed completion log-prob wrt all adapter B's: [N, P] fp32 on the model device."""
    for a in adapters:
        a.capture = True
        a.B.requires_grad_(True)
    rows = []
    for i in range(0, len(examples), batch_size):
        ids, mask, att = collate(examples[i:i + batch_size], pad_id, adapters[0].B.device)
        completion_logprob(model, ids, mask, att).sum().backward()
        rows.append(torch.cat([a.example_grads(len(ids)) for a in adapters], 1))
        for a in adapters:
            a.B.grad = None
    for a in adapters:
        a.capture = False
        a.B.requires_grad_(False)
    return torch.cat(rows)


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
