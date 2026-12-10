import copy

import torch

from lib.entk import (add_lora, collate, completion_logprob, eigendirections, entk_eigvecs, get_flat, group_kernel, per_example_grads, set_flat, significance)


def test_per_example_grads_match_autograd(tiny_model):
    torch.manual_seed(0)
    model = copy.deepcopy(tiny_model).requires_grad_(False)
    adapters, names = add_lora(model, [0, 1], ["mlp.down_proj", "self_attn.o_proj"], 4, 2.0, 0)
    set_flat(adapters, torch.randn(sum(a.B.numel() for a in adapters)) * 0.1)
    ex = [(torch.randint(0, 100, (n,)).tolist(), [0] * 3 + [1] * (n - 3)) for n in (9, 6, 12)]
    G = per_example_grads(model, adapters, ex, 0, 2, torch.float32)
    for a in adapters:
        a.B.requires_grad_(True)
    for i, e in enumerate(ex):
        completion_logprob(model, *collate([e], 0, "cpu")).sum().backward()
        ref = torch.cat([a.B.grad.flatten() for a in adapters])
        assert torch.allclose(G[i], ref, atol=1e-4, rtol=1e-3)
        for a in adapters:
            a.B.grad = None
    assert len(names) == 4 and names[0].endswith("layers.0.mlp.down_proj")


def test_entk_eigvecs_orthonormal_and_span():
    torch.manual_seed(0)
    G = torch.randn(6, 50)
    V, lam = entk_eigvecs(G, False, False)
    assert torch.allclose(V.T @ V, torch.eye(6), atol=1e-4)
    assert torch.allclose(V @ (V.T @ G[0]), G[0], atol=1e-3)
    assert (lam[:-1] >= lam[1:]).all()


def test_group_kernel_and_significance():
    torch.manual_seed(0)
    G = torch.randn(12, 40)
    members = [list(range(0, 6)), list(range(6, 12))]
    adv = torch.randn(12)
    for mem in members:
        adv[mem] -= adv[mem].mean()
    g = adv @ G
    lam, L = group_kernel(G, members, 16)
    assert lam.shape == (10,) and L.shape == (12, 10)
    keep = torch.tensor([7, 0, 3])
    V = eigendirections(G, L[:, keep], lam[keep], 16)
    assert torch.allclose(V @ V.T, torch.eye(3), atol=1e-4)
    assert torch.allclose(L[:, keep], G @ V.T, atol=1e-3)
    assert abs(lam.sum().item() - (G * G).sum().item()) < 1e-2 * lam.sum().item()
    c, z = significance(L, adv, members)
    assert abs((c ** 2 / lam).sum().item() / (adv @ adv).item() - 1) < 1e-3
    assert abs((c ** 2).sum().item() / (g @ g).item() - 1) < 1e-3
