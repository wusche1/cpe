import pytest
import torch

from lib.grpo import Policy, completion_logprobs, group_advantages, grpo_loss, train_step


@pytest.fixture()
def policy(tiny_model, tmp_path):
    tiny_model.save_pretrained(tmp_path / "base")
    return Policy(str(tmp_path / "base"), "AutoModelForCausalLM",
                  {'r': 2, 'lora_alpha': 4, 'lora_dropout': 0.0, 'target_modules': ["q_proj", "o_proj"]},
                  lr=1.0e-2, device="cpu", dtype="float32", gradient_checkpointing=False)


def test_group_advantages():
    adv = group_advantages([1.0, 0.0, 1.0, 1.0, -2.0, 1.0], 3, True, 1e-6)
    assert torch.allclose(adv[3:].sum(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(adv[:3], torch.tensor([1., -2., 1.]) / 3 / torch.tensor([1., 0., 1.]).std())
    assert torch.equal(group_advantages([1.0, 1.0], 2, True, 1e-6), torch.zeros(2))
    assert torch.allclose(group_advantages([2.0, 0.0], 2, False, 1e-6), torch.tensor([1., -1.]))


def test_loss_on_policy_is_policy_gradient():
    logp = torch.log(torch.tensor([[0.5, 0.2, 0.9]])).requires_grad_()
    mask = torch.tensor([[0., 1., 1.]])
    loss, s = grpo_loss(logp, logp.detach(), torch.tensor([2.0]), mask, 0.2, 0.2)
    loss.backward()
    assert torch.allclose(logp.grad, -2.0 * mask)
    assert s['clipped'].item() == 0 and s['ratio_sum'].item() == pytest.approx(2.0)


def test_loss_clips():
    old = torch.zeros(1, 2)
    logp = torch.log(torch.tensor([[1.5, 0.5]])).requires_grad_()
    mask = torch.ones(1, 2)
    # A>0: ratio 1.5 above 1+eps is clipped (no grad), 0.5 below 1-eps is not
    loss, s = grpo_loss(logp, old, torch.tensor([1.0]), mask, 0.2, 0.2)
    loss.backward()
    assert logp.grad[0, 0] == 0 and logp.grad[0, 1] != 0 and s['clipped'].item() == 1
    assert s['ratio_max'].item() == pytest.approx(1.5) and s['ratio_min'].item() == pytest.approx(0.5)
    logp.grad = None
    loss, s = grpo_loss(logp, old, torch.tensor([-1.0]), mask, 0.2, 0.2)
    loss.backward()
    assert logp.grad[0, 0] != 0 and logp.grad[0, 1] == 0


def test_kl_zero_at_reference():
    logp = torch.randn(2, 3)
    _, s = grpo_loss(logp, logp, torch.ones(2), torch.ones(2, 3), 0.2, 0.2, logp, 0.1)
    assert s['kl_sum'].abs().max() < 1e-6


def test_completion_logprobs_match_unpadded(tiny_model):
    gen = torch.Generator().manual_seed(0)
    p = [torch.randint(0, 128, (n,), generator=gen).tolist() for n in (5, 9)]
    c = [torch.randint(0, 128, (n,), generator=gen).tolist() for n in (4, 2)]
    with torch.no_grad():
        lp, mask = completion_logprobs(tiny_model, p, c, 0.7)
        for i in range(2):
            ids = torch.tensor([p[i] + c[i]])
            ref = torch.log_softmax(tiny_model(ids).logits[0, :-1] / 0.7, -1)
            ref = ref[torch.arange(len(p[i]) - 1, ids.shape[1] - 1), ids[0, len(p[i]):]]
            assert torch.allclose(lp[i, -len(c[i]):], ref, atol=1e-5)
            assert mask[i].sum() == len(c[i])


def _rollouts(policy):
    gen = torch.Generator().manual_seed(1)
    out = []
    for i, adv in enumerate([1.0, -1.0, 0.5, 0.0]):
        p = torch.randint(0, 128, (6,), generator=gen).tolist()
        c = torch.randint(0, 128, (3 + i,), generator=gen).tolist()
        with torch.no_grad():
            lp, _ = completion_logprobs(policy.model, [p], [c], 1.0)
        out.append({'prompt_ids': p, 'completion_ids': c, 'old_logp': lp[0].tolist(), 'adv': adv})
    return out


def test_train_step(policy):
    rollouts = _rollouts(policy)
    before = [p.detach().clone() for p in policy.params]
    stats, grad_norm = train_step(policy, rollouts, 1.0, 2, 0.2, 0.2, 0.0, 1.0)
    assert len(stats) == 3                   # the adv=0 sample is skipped
    assert grad_norm > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.params))
    assert all(s['ratio_sum'] / s['tokens'] == pytest.approx(1.0, abs=1e-5) for s in stats)


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_fa_policy(tiny_model, tmp_path, gradient_checkpointing):
    from lib.entk import get_flat, per_example_grads
    from lib.grpo import FAPolicy
    from peft import PeftModel

    tiny_model.save_pretrained(tmp_path / "base")
    fa = {'layers': [0, 3], 'modules': ["mlp.down_proj", "self_attn.o_proj"], 'r': 2, 'scale': 2.0, 'seed': 0}
    policy = FAPolicy(str(tmp_path / "base"), "AutoModelForCausalLM", fa, lr=1.0e-2, device="cpu",
                      dtype="float32", gradient_checkpointing=gradient_checkpointing)
    rollouts = _rollouts(policy)
    A = [a.A.clone() for a in policy.adapters]
    # the batch gradient before clipping (one SGD step from B = 0) is the ratio-1 GRPO ascent direction
    # sum_i adv_i G_i / n_tok
    G = per_example_grads(policy.model, policy.adapters, [
        (r['prompt_ids'] + r['completion_ids'], [0] * len(r['prompt_ids']) + [1] * len(r['completion_ids']))
        for r in rollouts], 0, 2, torch.float32)
    g = torch.tensor([r['adv'] for r in rollouts]) @ G / sum(len(r['completion_ids']) for r in rollouts)
    for p in policy.params:
        p.requires_grad_(True)
    policy.opt = torch.optim.SGD(policy.params, lr=1.0)
    train_step(policy, rollouts, 1.0, 2, 0.2, 0.2, 0.0, 1.0e9)
    assert g.norm() > 0 and torch.allclose(get_flat(policy.adapters), g, atol=1e-6, rtol=1e-3)
    assert all(torch.equal(a.A, b) for a, b in zip(policy.adapters, A))

    p, c = [[1, 2, 3, 4]], [[5, 6, 7]]
    fresh = type(tiny_model).from_pretrained(tmp_path / "base")
    fresh = PeftModel.from_pretrained(fresh, policy.save(str(tmp_path / "saved")))
    with torch.no_grad():
        assert torch.allclose(completion_logprobs(policy.model, p, c, 1.0)[0],
                              completion_logprobs(fresh, p, c, 1.0)[0], atol=1e-5)
