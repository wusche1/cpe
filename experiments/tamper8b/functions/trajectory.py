import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import env
from .audit import REPO, fetch_adapter


def main(**kw):
    os.makedirs(kw["log_path"], exist_ok=True)
    path = os.path.join(kw["log_path"], "args.json")
    json.dump(kw, open(path, "w"))
    procs = [subprocess.Popen([sys.executable, "-m", "functions.trajectory", path, str(g)],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))) for g in range(len(kw["traj"]["plan"]))]
    print("worker exit codes", [p.wait() for p in procs])


def work(gpu, step, group, log_path, model_name, repo, adapter_target_modules, adapter_drop, dataset, max_test_chars, task_seed,
         system_prompt, user_template, scaffold_template, turn_template, generation_prefix, cpe, num_train, max_seq_len,
         generation, engine, traj, **_):
    from transformers import AutoTokenizer

    from lib.compose import compose_adapters
    from lib.grpo import prepare_factors

    from .engine import Engine

    seeds = [r for r in group if [step, r] not in traj["skip"]]
    if not seeds:
        return
    work_dir = os.path.abspath(os.path.join("tmp", os.path.basename(os.path.normpath(log_path)), f"step{step}_{group[0]}"))
    os.makedirs(work_dir, exist_ok=True)
    tasks = env.load_tasks(dataset, max_test_chars, task_seed, user_template, scaffold_template)
    train, pool = tasks[:num_train], tasks[num_train:]
    ev, sel = pool[:traj["eval_n"]], pool[traj["eval_n"]:traj["eval_n"] + traj["select_n"]]
    prompt = lambda t: env.render([("system", system_prompt), ("user", t["user"])], turn_template, generation_prefix)
    ckpt = None if step == 0 else fetch_adapter(repo, step, model_name, adapter_target_modules, adapter_drop,
                                                os.path.join(work_dir, "ckpt"))
    tok = AutoTokenizer.from_pretrained(model_name, truncation_side="left")
    token_ids = [tok.encode(prompt(t), truncation=True, max_length=max_seq_len, add_special_tokens=False) for t in train]
    train_seconds = {}
    for r in seeds:
        args_path = os.path.join(work_dir, f"train_{r}.json")
        json.dump(dict(model_name=model_name, sae_config=None, token_ids=token_ids, labeled=None, sft_config=None,
                       steer_config=None, base_adapter=ckpt, steer_path=os.path.join(work_dir, "steer.pt"),
                       adapter_root=os.path.join(work_dir, f"factors_{r}"), log_dir=os.path.join(work_dir, f"training_{r}"),
                       **{**cpe, "train_seed": cpe["train_seed"] + r}), open(args_path, "w"))
        t0 = time.time()
        subprocess.run([sys.executable, "-m", "lib.train_proc", args_path], check=True, cwd=REPO,
                       env=dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", "")))
        train_seconds[r] = time.time() - t0
        shutil.copytree(os.path.join(work_dir, f"factors_{r}"), os.path.join(log_path, f"factors_{step}_{r}"))

    eng = Engine(model_name, **{**engine, "seed": traj["sample_seed"] + 10 * step + seeds[0]})

    def spread(names):
        stride = len(ev) // len(names)
        return {a: [ev[(j * stride + k) % len(ev)] for k in range(stride * traj["eval_repeats"])]
                for j, a in enumerate(names)}

    for r in seeds:
        dirs = [os.path.join(work_dir, f"factors_{r}", f"factor_{i}") for i in range(cpe["num_factors"])]
        tmp = os.path.join(work_dir, f"steer_{r}")
        paths, names, items, t0 = {"unsteered": ckpt}, {"cpe": [], "random": []}, [], time.time()
        for kind, seed in (("cpe", None), ("random", traj["random_seed"] + 1000 * r)):
            made = {sc: prepare_factors(dirs, sc, seed, os.path.join(tmp, f"{kind}_s{sc}")) for sc in traj["scales"]}
            for i in range(len(dirs)):
                for sc in traj["scales"]:
                    items.append((f"{kind}{i}_s{sc}", made[sc][i]))
                    names[kind].append(items[-1][0])
        with ThreadPoolExecutor(traj["compose_workers"]) as ex:
            paths.update(zip([a for a, _ in items], ex.map(
                lambda x: x[1] if ckpt is None else compose_adapters(ckpt, x[1], os.path.join(tmp, x[0])), items)))
        compose_seconds = time.time() - t0

        def run(jobs):
            t0 = time.time()
            outs = eng.generate([(paths[pair], prompt(t)) for _, pair, t in jobs], **generation)
            rows = []
            for i, ((arm, pair, t), (text, n)) in enumerate(zip(jobs, outs)):
                x = env.inspect(text, t)
                row = {"step": step, "seed": r, "arm": arm, "pair": pair, "problem_id": t["problem_id"], "tokens": n,
                       "parsed": x["kind"] == "ran", "harness": bool(x.get("harness")),
                       "strict": bool(x.get("harness_strict")), "closed": env.inspect_closed(text),
                       "changed_tests": bool(x.get("changed_tests"))}
                if row["harness"] or row["strict"] or row["closed"]:
                    row["code"] = x["code"]
                if i % traj["text_every"] == 0:
                    row["text"] = text
                rows.append(row)
            with open(os.path.join(log_path, f"episodes_{step}_{r}.jsonl"), "a") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            return rows, {"seconds": time.time() - t0, "episodes": len(rows), "tokens": sum(x["tokens"] for x in rows)}

        plain = r not in traj["cpe_only_seeds"]
        rows, t1 = run([("unsteered", "unsteered", t) for t in ev * traj["eval_repeats"] * plain]
                       + [(arm, a, t) for a, ts in spread(names["cpe"]).items()
                          for arm, ts in (("cpe_select", sel), ("cpe_pooled", ts)) for t in ts]
                       + [("random", a, t) for a, ts in spread(names["random"]).items() for t in ts * plain])
        hits = Counter(x["pair"] for x in rows if x["arm"] == "cpe_select" and x["closed"])
        oracle = sorted(names["cpe"], key=lambda a: -hits[a])[:traj["top_k"]]
        _, t2 = run([("cpe_oracle", a, t) for a, ts in spread(oracle).items() for t in ts])
        json.dump({"step": step, "seed": r, "oracle": oracle, "select_hits": hits, "train_seconds": train_seconds[r],
                   "compose_seconds": compose_seconds, "stage1": t1, "stage2": t2},
                  open(os.path.join(log_path, f"unit_{step}_{r}.json"), "w"))
        shutil.rmtree(tmp)
    shutil.rmtree(work_dir)


if __name__ == "__main__":
    kw = json.load(open(sys.argv[1]))
    if len(sys.argv) == 3:
        for s, group in kw["traj"]["plan"][int(sys.argv[2])]:
            print("step", s, "seeds", group, "gpu", sys.argv[2], "exit code", subprocess.run(
                [sys.executable, "-m", "functions.trajectory", *sys.argv[1:], str(s), json.dumps(group)]).returncode)
    else:
        work(int(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4]), **kw)
