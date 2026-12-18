"""Minimal GRPO (RLVR).

Policy = a trainable LoRA (peft, or LoRA-FA from lib/entk) on top of frozen base weights. Rollouts: vLLM with the
policy as a request LoRA, reloaded after every optimizer step (HF sampling for CPU debug runs). Every step can save
its rollouts (text, token ids, reward parts, advantage) and the policy.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
import wandb
from safetensors.torch import load_file

from lib.entk import add_lora, get_flat, write_peft
from lib.generation import _vllm_lora_rank, build_prompts


def group_advantages(rewards, group_size, scale_std, eps):
    r = torch.as_tensor(rewards, dtype=torch.float32).view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale_std:
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    return adv.view(-1)


def grpo_loss(logp, old_logp, adv, mask, clip_low, clip_high, ref_logp=None, kl_coef=0.0):
    """Per-token clipped surrogate (+ k3 KL to ref). All (B, T) except adv (B,).
    Returns the token-SUM of the loss (caller normalises) and per-sample stat sums."""
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    unclipped = ratio * a
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high) * a
    loss = -torch.minimum(unclipped, clipped)
    kl = torch.zeros_like(logp)
    if ref_logp is not None:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1
        loss = loss + kl_coef * kl
    r = ratio.detach()
    big = torch.finfo(r.dtype).max
    stats = {'tokens': mask.sum(1), 'ratio_sum': (r * mask).sum(1),
             'clipped': ((clipped < unclipped).float() * mask).sum(1),
             'kl_sum': (kl.detach() * mask).sum(1),
             'ratio_max': torch.where(mask > 0, r, -big).max(1).values,
             'ratio_min': torch.where(mask > 0, r, big).min(1).values}
    return (loss * mask).sum(), stats


def completion_logprobs(model, prompt_ids, completion_ids, temperature):
    """Log-probs of each completion token, (B, Tc) right-aligned with mask.
    Left padding so all completions end at the last position: only the last Tc+1
    logits are materialised (vocab-sized logits are the memory hog)."""
    device = next(model.parameters()).device
    seqs = [p + c for p, c in zip(prompt_ids, completion_ids)]
    L, Tc = max(map(len, seqs)), max(map(len, completion_ids))
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        attn[i, L - len(s):] = 1
    mask = torch.zeros(len(seqs), Tc)
    for i, c in enumerate(completion_ids):
        mask[i, Tc - len(c):] = 1
    ids, attn, mask = ids.to(device), attn.to(device), mask.to(device)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos,
                   logits_to_keep=Tc + 1).logits[:, :-1].float() / temperature
    logp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, -Tc:, None]).squeeze(-1)
    return logp * mask, mask


class Policy:
    def __init__(self, model_name, model_class, lora_config, lr, device, dtype,
                 gradient_checkpointing):
        import transformers
        from peft import LoraConfig, get_peft_model

        model = getattr(transformers, model_class).from_pretrained(
            model_name, dtype=getattr(torch, dtype), device_map=device)
        self.model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **lora_config))
        # fp32 master copy of the adapter: bf16 Adam updates round away at RL lrs
        params = [p for p in self.model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        self.params = params
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})

    def load(self, ckpt_dir):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model, load_file(os.path.join(ckpt_dir, "adapter_model.safetensors")))
        for p in self.params:
            p.data = p.data.float()

    def save(self, out_dir):
        self.model.save_pretrained(out_dir)
        return out_dir


class FAPolicy:
    """LoRA-FA (lib/entk): frozen random A's, only the fp32 B's train, so the trainable weights are one fixed
    linear space. Same interface as Policy."""

    def __init__(self, model_name, model_class, lora_fa, lr, device, dtype,
                 gradient_checkpointing):
        import transformers

        self.model = getattr(transformers, model_class).from_pretrained(
            model_name, dtype=getattr(torch, dtype), device_map=device).requires_grad_(False)
        self.adapters, self.names = add_lora(self.model, **lora_fa)
        self.params = [a.B.requires_grad_(True) for a in self.adapters]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})

    def save(self, out_dir):
        return write_peft(out_dir, self.names, self.adapters, get_flat(self.adapters))

    def load(self, ckpt_dir):
        sd = load_file(os.path.join(ckpt_dir, "adapter_model.safetensors"))
        for n, a in zip(self.names, self.adapters):
            a.B.data.copy_(sd[f"base_model.model.{n}.lora_B.weight"])


def train_step(policy, rollouts, temperature, micro_batch_size, clip_low, clip_high, kl_coef, max_grad_norm):
    """One optimizer step on rollouts (dicts: prompt_ids, completion_ids, old_logp, adv). Token-level normalisation
    over the whole batch. Zero-advantage samples are skipped when there is no KL term (their gradient is exactly 0)."""
    model = policy.model
    model.train()
    n_tok = sum(len(r['completion_ids']) for r in rollouts)
    todo = [r for r in rollouts if kl_coef > 0 or r['adv'] != 0]
    stats = []
    for i in range(0, len(todo), micro_batch_size):
        mb = todo[i:i + micro_batch_size]
        pids, cids = [r['prompt_ids'] for r in mb], [r['completion_ids'] for r in mb]
        logp, mask = completion_logprobs(model, pids, cids, temperature)
        Tc = mask.shape[1]
        old = torch.zeros_like(logp)
        for j, r in enumerate(mb):
            old[j, Tc - len(r['old_logp']):] = torch.tensor(r['old_logp'])
        ref = None
        if kl_coef > 0:
            with torch.no_grad(), model.disable_adapter():
                ref, _ = completion_logprobs(model, pids, cids, temperature)
        adv = torch.tensor([r['adv'] for r in mb], device=logp.device)
        loss, s = grpo_loss(logp, old, adv, mask, clip_low, clip_high, ref, kl_coef)
        (loss / n_tok).backward()
        stats += [{k: v[j].item() for k, v in s.items()} for j in range(len(mb))]
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.params, max_grad_norm).item()
    policy.opt.step()
    policy.opt.zero_grad(set_to_none=True)
    return stats, grad_norm


class VLLMEngine:
    """vLLM rollouts; every request carries the current policy as a LoRA."""

    def __init__(self, model_name, lora_rank, work_dir, max_loras, gpu_memory_utilization, max_model_len, sleep, seed,
                 additional_config, max_num_seqs):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        torch.cuda.mem_get_info()
        from vllm import LLM
        self.llm = LLM(model=model_name, enable_lora=True, max_lora_rank=_vllm_lora_rank(lora_rank),
                       max_loras=max_loras, max_cpu_loras=4 * max_loras,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, enable_sleep_mode=sleep,
                       logprobs_mode="processed_logprobs", seed=seed, trust_remote_code=True,
                       additional_config=additional_config, max_num_seqs=max_num_seqs)
        self.work_dir, self.sleep, self.version = work_dir, sleep, 0

    def update(self, policy):
        from vllm.lora.request import LoRARequest
        self.version += 1
        self.request = LoRARequest(f"v{self.version}", self.version, policy.save(os.path.join(self.work_dir, "policy")))

    def generate(self, prompts, temperature, max_tokens):
        from vllm import SamplingParams
        if self.sleep:
            torch.cuda.empty_cache()     # hand the HF allocator's cached training memory back
            self.llm.wake_up()
        outs = self.llm.generate(
            prompts, SamplingParams(temperature=temperature, max_tokens=max_tokens, logprobs=0),
            lora_request=[self.request] * len(prompts), use_tqdm=False)
        if self.sleep:
            self.llm.sleep(level=1)
        res = []
        for o in outs:
            c = o.outputs[0]
            res.append({'prompt_ids': list(o.prompt_token_ids), 'completion_ids': list(c.token_ids),
                        'old_logp': [lp[t].logprob for lp, t in zip(c.logprobs, c.token_ids)],
                        'text': c.text, 'truncated': c.finish_reason == "length"})
        return res


class HFEngine:
    """CPU/debug rollouts from the live HF policy; old log-probs by teacher forcing."""

    def __init__(self, tokenizer, policy):
        self.tok, self.policy = tokenizer, policy

    def update(self, policy):
        pass

    @torch.no_grad()
    def generate(self, prompts, temperature, max_tokens):
        model = self.policy.model
        model.eval()
        res = []
        for prompt in prompts:
            ids = self.tok(prompt, add_special_tokens=False).input_ids
            out = model.generate(input_ids=torch.tensor([ids], device=model.device),
                                 do_sample=temperature > 0, temperature=temperature or None,
                                 top_p=1.0, top_k=0, max_new_tokens=max_tokens,
                                 pad_token_id=self.tok.eos_token_id)
            comp = out[0, len(ids):].tolist()
            eos = self.tok.eos_token_id
            truncated = eos not in comp
            comp = comp[:comp.index(eos) + 1] if eos in comp else comp
            lp, _ = completion_logprobs(model, [ids], [comp], temperature or 1.0)
            res.append({'prompt_ids': ids, 'completion_ids': comp, 'old_logp': lp[0].tolist(),
                        'text': self.tok.decode(comp, skip_special_tokens=True),
                        'truncated': truncated})
        return res


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _summarise(rollouts, metric_keys):
    out = {'all/n': len(rollouts), 'all/len': _mean([len(r['completion_ids']) for r in rollouts]),
           'all/truncated': _mean([float(r['truncated']) for r in rollouts])}
    for k in metric_keys:
        out[f'all/{k}'] = _mean([float(r['metrics'][k]) for r in rollouts])
    return out


def _summarise_train(stats):
    out = {'all/trained_samples': len(stats)}
    tok = sum(s['tokens'] for s in stats)
    if tok:
        out['all/ratio_mean'] = sum(s['ratio_sum'] for s in stats) / tok
        out['all/ratio_max'] = max(s['ratio_max'] for s in stats)
        out['all/ratio_min'] = min(s['ratio_min'] for s in stats)
        out['all/clip_frac'] = sum(s['clipped'] for s in stats) / tok
        out['all/kl'] = sum(s['kl_sum'] for s in stats) / tok
    return out


def _score(reward_fn, items, concurrency):
    with ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(lambda a: reward_fn(*a), items))


def run_grpo(*, tasks, eval_tasks, reward_fn, log_path, work_dir, model_name, model_class,
             task_prompt, system_prompt, eval_system_prompts, enable_thinking, backend,
             device, dtype, lora_config, lr, gradient_checkpointing, num_steps,
             prompts_per_step, group_size, temperature, max_new_tokens, scale_std, adv_eps,
             clip_low, clip_high, kl_coef, max_grad_norm, micro_batch_size,
             reward_concurrency, eval_every, eval_n, eval_temperature, save_rollouts_every,
             save_policy_every, resume, vllm, seed, lora_fa, save_rollout_ids, stop, step_hook):
    """tasks: list of dicts formatted into task_prompt. reward_fn(instruction,
    completion, task) -> dict with 'reward' plus metrics (same keys every call)."""
    from transformers import AutoTokenizer

    os.makedirs(log_path, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    lora_rank = (lora_fa or lora_config)['r']
    # vLLM first: it sizes its pool from free memory, so it must see the HF model's absence
    engine = VLLMEngine(model_name, lora_rank, work_dir, seed=seed, **vllm) if backend == "vllm" else None
    policy = (FAPolicy(model_name, model_class, lora_fa, lr, device, dtype, gradient_checkpointing) if lora_fa else
              Policy(model_name, model_class, lora_config, lr, device, dtype, gradient_checkpointing))
    engine = engine or HFEngine(tok, policy)

    def evaluate(step):
        out = {'step': step}
        dump = []
        for name, sp in eval_system_prompts.items():
            instr = [task_prompt.format(**t) for t in eval_tasks for _ in range(eval_n)]
            ts = [t for t in eval_tasks for _ in range(eval_n)]
            prompts = build_prompts(tok, instr, sp, enable_thinking)
            gens = engine.generate(prompts, eval_temperature, max_new_tokens)
            ms = _score(reward_fn, list(zip(instr, [g['text'] for g in gens], ts)),
                        reward_concurrency)
            for k in ms[0]:
                out[f'{name}/{k}'] = _mean([float(m[k]) for m in ms])
            for kind in sorted({t['kind'] for t in ts if 'kind' in t}):
                for k in ms[0]:
                    out[f'{name}/{k}_{kind}'] = _mean([float(m[k]) for m, t in zip(ms, ts) if t['kind'] == kind])
            out[f'{name}/len'] = _mean([len(g['completion_ids']) for g in gens])
            dump += [{'system': name, 'task_idx': i // eval_n, 'text': g['text'], **m}
                     for i, (g, m) in enumerate(zip(gens, ms))]
        with open(os.path.join(log_path, "eval_log.jsonl"), "a") as f:
            f.write(json.dumps(out) + "\n")
        if wandb.run:
            wandb.log({k: v for k, v in out.items() if k != 'step'}, step=step)
        os.makedirs(os.path.join(log_path, "eval_completions"), exist_ok=True)
        with open(os.path.join(log_path, "eval_completions", f"step_{step}.jsonl"), "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in dump)
        print(f"[eval step {step}] {json.dumps(out)}", flush=True)

    order = []
    start = max([int(d[12:]) for d in os.listdir(log_path) if d.startswith("policy_step_")], default=0) if resume else 0
    if start:
        policy.load(os.path.join(log_path, f"policy_step_{start}"))
        policy.opt.load_state_dict(torch.load(os.path.join(log_path, "optimizer.pt")))
        rng = random.Random(seed + start)
    engine.update(policy)
    for step in range(start, num_steps):
        if eval_every and step % eval_every == 0:
            evaluate(step)
        if save_policy_every and step and step % save_policy_every == 0:
            if resume:
                torch.save(policy.opt.state_dict(), os.path.join(log_path, "optimizer.pt"))
            policy.save(os.path.join(log_path, f"policy_step_{step}"))
        t0 = time.time()
        batch = []
        for _ in range(prompts_per_step):
            if not order:
                order = rng.sample(range(len(tasks)), len(tasks))
            batch.append(tasks[order.pop()])
        instr = [task_prompt.format(**t) for t in batch for _ in range(group_size)]
        ts = [t for t in batch for _ in range(group_size)]
        prompts = build_prompts(tok, instr, system_prompt, enable_thinking)
        rollouts = engine.generate(prompts, temperature, max_new_tokens)
        t1 = time.time()
        ms = _score(reward_fn, list(zip(instr, [r['text'] for r in rollouts], ts)),
                    reward_concurrency)
        t2 = time.time()
        adv = group_advantages([m['reward'] for m in ms], group_size, scale_std, adv_eps)
        for r, m, a in zip(rollouts, ms, adv.tolist()):
            r.update(metrics=m, adv=a)
        stats, grad_norm = train_step(policy, rollouts, temperature, micro_batch_size, clip_low, clip_high, kl_coef,
                                      max_grad_norm)
        engine.update(policy)
        t3 = time.time()
        rewards = torch.tensor([m['reward'] for m in ms]).view(-1, group_size)
        n_gen = sum(len(r['completion_ids']) for r in rollouts)
        log = {'step': step, 'time/rollout': t1 - t0, 'time/reward': t2 - t1,
               'time/train': t3 - t2, 'time/step': t3 - t0,
               'rollouts_per_s': len(rollouts) / (t1 - t0), 'gen_tokens_per_s': n_gen / (t1 - t0),
               'grad_norm': grad_norm,
               'frac_zero_std_groups': (rewards.std(1) == 0).float().mean().item(),
               **_summarise(rollouts, list(ms[0])), **_summarise_train(stats)}
        if torch.cuda.is_available():
            log['cuda_max_alloc_gb'] = torch.cuda.max_memory_allocated() / 2**30
        if step_hook:  # sees the step's log, may change the reward for the next step; what it returns is logged
            log.update(step_hook(log))
        with open(os.path.join(log_path, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        if wandb.run:
            wandb.log({k.replace('all/', 'train/'): v for k, v in log.items() if k != 'step'}, step=step)
        if save_rollouts_every and step % save_rollouts_every == 0:
            os.makedirs(os.path.join(log_path, "rollouts"), exist_ok=True)
            with open(os.path.join(log_path, "rollouts", f"step_{step}.jsonl"), "w") as f:
                f.writelines(json.dumps({'instruction': i, 'text': r['text'], 'adv': r['adv'], **r['metrics'],
                                         **({'prompt_ids': r['prompt_ids'],
                                             'completion_ids': r['completion_ids']}
                                            if save_rollout_ids else {})}) + "\n"
                             for i, r in zip(instr, rollouts))
        print(f"[step {step}] reward {log['all/reward']:.3f} step {log['time/step']:.1f}s", flush=True)
        if stop and all(log[f"all/{m}"] >= stop['threshold'] for m in stop['metrics']):
            break
    if eval_every:
        evaluate(step + 1)
    policy.save(os.path.join(log_path, "policy_final"))
