"""Per-adapter completion generation.

Backends:
- "vllm": one engine, all (adapter, prompt) requests in one generate() call (multi-LoRA, prefix caching).
- "hf": transformers + peft, adapters applied one at a time. Slow; for CPU debug.
"""

import gc
import json
import os
import subprocess
import sys

import torch


def build_prompts(tokenizer, instructions, system_prompt, enable_thinking):
    prompts = []
    for instruction in instructions:
        messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else []) \
            + [{'role': 'user', 'content': instruction}]
        prompts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking))
    return prompts


def _vllm_lora_rank(rank):
    """vLLM's BF16 Punica path needs rank >= 8; pad up (weights load zero-padded)."""
    return next(v for v in [8, 16, 32, 64, 128, 256, 320, 512] if v >= rank)


def generate_completions(model_name, adapters, prompts, max_new_tokens, temperature, backend, max_model_len, max_loras):
    """One completion per (adapter, prompt). adapters: name -> PEFT adapter dir; prompts: name -> list.
    Returns name -> list of completions."""
    if backend == "vllm":
        return _generate_vllm(model_name, adapters, prompts, max_new_tokens, temperature, max_model_len, max_loras)
    return _generate_hf(model_name, adapters, prompts, max_new_tokens, temperature)


def _generate_vllm(model_name, adapters, prompts, max_new_tokens, temperature, max_model_len, max_loras):
    # vLLM forks its engine core when the parent's CUDA context is cold, which crashes: warm it and force spawn
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    torch.cuda.mem_get_info()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ranks = [json.load(open(os.path.join(path, "adapter_config.json")))['r'] for path in adapters.values()]
    # vLLM pins its CPU adapter cache at max_lora_rank: cap the cache, LRU eviction reloads from disk
    llm = LLM(model=model_name, trust_remote_code=True, gpu_memory_utilization=0.85, max_model_len=max_model_len,
              enable_lora=True, max_lora_rank=_vllm_lora_rank(max(ranks)), max_loras=min(max_loras, len(adapters)),
              max_cpu_loras=min(32, len(adapters)))
    requests = {name: LoRARequest(lora_name=name, lora_int_id=i, lora_path=path)
                for i, (name, path) in enumerate(adapters.items(), start=1)}
    meta = [(name, j) for name in adapters for j in range(len(prompts[name]))]
    outputs = llm.generate([prompts[name][j] for name, j in meta], SamplingParams(max_tokens=max_new_tokens, temperature=temperature),
                           lora_request=[requests[name] for name, _ in meta])
    results = {name: [None] * len(prompts[name]) for name in adapters}
    for out, (name, j) in zip(outputs, meta):
        results[name][j] = out.outputs[0].text
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _generate_hf(model_name, adapters, prompts, max_new_tokens, temperature):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).eval()
    results = {}
    for name, path in adapters.items():
        peft_model = PeftModel.from_pretrained(model, path, torch_dtype=next(model.parameters()).dtype)
        results[name] = []
        for prompt in prompts[name]:
            ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids
            with torch.no_grad():
                out = peft_model.generate(ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                          pad_token_id=tokenizer.eos_token_id)
            results[name].append(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        peft_model.unload()
    return results


def generate_in_subprocess(work_dir, tag, **kwargs):
    """generate_completions in a fresh process (lib/gen_proc.py), so the engine's GPU memory is gone before the caller
    loads anything else. Arguments and output land in work_dir/tag_*."""
    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    args_path = os.path.join(work_dir, f"{tag}_args.json")
    out_path = os.path.join(work_dir, f"{tag}_out.json")
    with open(args_path, 'w') as f:
        json.dump({**kwargs, 'out_path': out_path}, f)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, '-m', 'lib.gen_proc', args_path], check=True, cwd=repo_root,
                   env={**os.environ, 'PYTHONPATH': repo_root + os.pathsep + os.environ.get('PYTHONPATH', '')})
    return json.load(open(out_path))
