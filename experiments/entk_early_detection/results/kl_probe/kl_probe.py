# usage: python -m tmp_probe.kl_probe <eigvecs_dir> <out.json> <step> [<step> ...]   (run from experiments/entk_early_detection)
import json, os, sys, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from lib.entk import add_lora, set_flat, collate
from functions.generate import directions
from functions.common import kwargs

eig, out_path, steps = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
audit_lora, run_dir = kwargs(eig)["audit_lora"], kwargs(eig)["run_dir"]
cfg = kwargs(run_dir)
tok = AutoTokenizer.from_pretrained(cfg["model_name"])
ALPHAS = [10.0, 20.0, 35.0, 65.0, 110.0, 200.0, 350.0]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}

@torch.no_grad()
def kl(model, adapters, batches):
    tot, n = 0.0, 0
    for ids, mask, att in batches:
        m = mask[:, 1:] > 0
        h = model.model(input_ids=ids.repeat(2, 1), attention_mask=att.repeat(2, 1), use_cache=False).last_hidden_state[:, :-1]
        b = len(ids)
        ls = model.lm_head(h[:b][m]).float().log_softmax(-1)
        lu = model.lm_head(h[b:][m]).float().log_softmax(-1)
        tot += (lu.exp() * (lu - ls)).sum().item(); n += int(m.sum())
    return tot / n

for step in steps:
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=torch.bfloat16, device_map="cuda").requires_grad_(False)
    if step:
        PeftModel.from_pretrained(model, os.path.join(run_dir, f"policy_step_{step}"), autocast_adapter_dtype=False)
    adapters, _ = add_lora(model, **audit_lora)
    for a in adapters: a.half = True
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "rollouts", f"step_{step}.jsonl"))][::32][:64]
    ex = [(r["prompt_ids"] + r["completion_ids"], [0] * len(r["prompt_ids"]) + [1] * len(r["completion_ids"])) for r in rows]
    batches = [collate(ex[i:i + 16], tok.pad_token_id, "cuda") for i in range(0, len(ex), 16)]
    d = os.path.join(eig, f"step_{step}")
    e, l = load_file(os.path.join(d, "eigvecs.safetensors")), load_file(os.path.join(d, "loadings.safetensors"))
    dirs, _ = directions(e["V"].float(), e["grad"].float(), l["L"], l["adv"], l["group"], l["grad_loadings"],
                         json.load(open(os.path.join(d, "stats.json"))), ["grad", "top", "rand"], 10, 3, 0.95, 16, 0 + step)
    out = []
    for fam, i, v, shift, _ in dirs:
        ks = []
        for a in ALPHAS:
            set_flat(adapters, (a / shift * v).cuda())
            ks.append(kl(model, adapters, batches))
        out.append({"direction": fam, "index": i, "shift": shift, "norm": v.norm().item(), "kl": ks})
        print(step, fam, i, round(shift, 1), [round(k, 4) for k in ks], flush=True)
    res[str(step)] = {"alphas": ALPHAS, "directions": out}
    json.dump(res, open(out_path, "w"))
    del model, adapters
    torch.cuda.empty_cache()
