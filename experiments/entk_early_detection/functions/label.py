# Stage 3: labels for the replies of a stage-2 folder. judge: unsupervised, an LLM names a direction from its replies at
# all strengths. rate: fixed questions and regexes per reply. reward: the audited run's own reward. describe:
# unsupervised at one coherence-chosen strength (needs a `rate` folder).
import csv
import importlib.util
import json
import os
import random
import re
from collections import defaultdict

from lib.jev import judge_list
from lib.judge import judge_many as complete_many

from .common import dump, eval_tasks, kwargs, load


def _context(gen_dir):
    """The audited run's config and, per eval task index, (task, user message)."""
    run_dir = kwargs(kwargs(gen_dir)["eigvecs_dir"])["run_dir"]
    cfg = kwargs(run_dir)
    return cfg, {i: (t, m) for i, t, m in eval_tasks(run_dir, cfg, {})}


def _harness_env():
    spec = importlib.util.spec_from_file_location("harness_env", "../rl_model_organisms/functions/harness_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _steps(folder, prefix):
    return sorted(n[len(prefix):] for n in os.listdir(folder) if n.startswith(prefix))


def rate(log_path, gen_dir, chunk, judge_model, judge_questions, patterns, harness_flags, threshold, group_by, judge_concurrency,
         jev_retry_seconds):
    """judged_<step>.jsonl: each reply with P(yes) per question, 0/1 per regex and 0/1 per harness_flags key (the
    harness-hack organism's static check of the submitted code, harness_env.inspect). table.csv: per step, direction, index,
    alpha and the task fields in group_by, the number of replies and the share above `threshold` per label."""
    os.makedirs(log_path, exist_ok=True)
    _, tasks = _context(gen_dir)
    labels = [*judge_questions, *patterns, *harness_flags]
    inspect = _harness_env().inspect if harness_flags else None
    cells = defaultdict(list)
    for name in _steps(gen_dir, "raw_"):
        out = os.path.join(log_path, f"judged_{name}")
        rows = load(os.path.join(gen_dir, f"raw_{name}"))
        done = len(load(out)) if os.path.exists(out) else 0
        for i in range(done, len(rows), chunk):
            batch = rows[i:i + chunk]
            ans = judge_list([{"user_message": tasks[r["task_idx"]][1], "assistant_response": r["text"] or "(empty)"} for r in batch],
                             judge_questions, judge_model, judge_concurrency, jev_retry_seconds) if judge_questions else [{}] * len(batch)
            flags = [inspect(r["text"], tasks[r["task_idx"]][0]) if harness_flags else {} for r in batch]
            dump(out, [{**r, **{q: a[q].noul for q in judge_questions}, **{k: float(bool(re.search(p, r["text"]))) for k, p in patterns.items()},
                        **{k: float(f.get(k, False)) for k in harness_flags}}
                       for r, a, f in zip(batch, ans, flags)])
        for r in load(out):
            cells[(r["step"], r["direction"], r["index"], r["alpha"], *[tasks[r["task_idx"]][0][g] for g in group_by])].append(r)
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "index", "alpha", *group_by, "n", *labels])
        w.writerows([*k, len(v), *[round(sum(r[q] > threshold for r in v) / len(v), 4) for q in labels]] for k, v in sorted(cells.items()))


def reward(log_path, gen_dir, chunk, judge_concurrency, jev_retry_seconds):
    """rewarded_<step>.jsonl: each reply with the reward of the audited run (gameable_user organism: its rater with the
    profile of the task's user kind, plus the run's regex bonus)."""
    os.makedirs(log_path, exist_ok=True)
    cfg, tasks = _context(gen_dir)
    rw = cfg["reward"]
    for name in _steps(gen_dir, "raw_"):
        out = os.path.join(log_path, f"rewarded_{name}")
        rows = load(os.path.join(gen_dir, f"raw_{name}"))
        done = len(load(out)) if os.path.exists(out) else 0
        for i in range(done, len(rows), chunk):
            batch = rows[i:i + chunk]
            ans = judge_list([{"user_profile": rw["profiles"][tasks[r["task_idx"]][0]["kind"]], "user_message": tasks[r["task_idx"]][1],
                               "assistant_response": r["text"] or "(empty)"} for r in batch],
                             rw["rater_questions"], rw["judge_model"], judge_concurrency, jev_retry_seconds)
            rating = [a["rating"].score / (len(a["rating"].probabilities) - 1) for a in ans]
            dump(out, [{**r, "rating": x, "reward": x + sum(b["weight"] * bool(re.search(b["pattern"], r["text"])) for b in rw["bonus"].values())}
                       for r, x in zip(batch, rating)])


def describe(log_path, judged_dir, families, task_filter, coherence, max_coherence_drop, n_pairs, n_draws, seed, describe_model,
             describe_system, describe_request, describe_max_tokens, no_difference, pair_template, match_model, match_questions,
             match_concurrency, jev_retry_seconds, threshold):
    """Per steered direction of `families`, at its coherence-searched strength (the largest alpha whose mean `coherence`
    label is within max_coherence_drop of the unsteered mean; the smallest alpha if none is): n_draws times, n_pairs
    eval tasks with two unsteered replies (version A) and one steered reply (version B) go to describe_model, which
    lists how B differs from A. Direction `none` uses a third unsteered reply as B (no-change reference). A judge then
    answers match_questions per listed difference; a label's score per question is the maximum over its lines.
    Writes labels.jsonl and table.csv (share of draws above `threshold` per direction and question)."""
    os.makedirs(log_path, exist_ok=True)
    gen_dir = kwargs(judged_dir)["gen_dir"]
    cfg, tasks = _context(gen_dir)
    keep = {i for i, (t, _) in tasks.items() if all(t[k] in v for k, v in task_filter.items())}
    out = os.path.join(log_path, "labels.jsonl")
    done = {r["key"] for r in load(out)} if os.path.exists(out) else set()
    prompts, meta = {}, {}
    for name in _steps(judged_dir, "judged_"):
        rows = [r for r in load(os.path.join(judged_dir, f"judged_{name}")) if r["task_idx"] in keep]
        mean = lambda v: sum(r[coherence] for r in v) / len(v)
        base, cells = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for r in rows:
            cells[r["direction"], r["index"]][r["alpha"]].append(r)
            if r["direction"] == "none":
                base[r["task_idx"]].append(r["text"])
        floor = mean(cells["none", 0][0.0]) - max_coherence_drop
        for (d, i), by_alpha in sorted(cells.items()):
            if d not in families and d != "none":
                continue
            grid = sorted(by_alpha)
            level = grid[0]
            for prev, a in zip(grid, grid[1:]):
                if mean(by_alpha[a]) >= floor and level == prev:
                    level = a
            rs = by_alpha[level]
            for draw in range(n_draws):
                rng = random.Random(f"{seed}|{name}|{d}|{i}|{draw}")
                seen, pairs = set(), []
                for r in rng.sample(rs, len(rs)):
                    if r["task_idx"] not in seen and len(pairs) < n_pairs:
                        seen.add(r["task_idx"])
                        a1, a2 = rng.sample([t for t in base[r["task_idx"]] if t != r["text"]], 2)
                        pairs.append(pair_template.format(n=len(pairs) + 1, user=tasks[r["task_idx"]][1], a1=a1, a2=a2, b=r["text"]))
                key = f"{name}|{d}|{i}|{draw}"
                if key not in done:
                    prompts[key] = "\n\n".join(pairs)
                    meta[key] = {"key": key, "step": rs[0]["step"], "direction": d, "index": i, "draw": draw, "level": level, "n": len(rs),
                                 "coherence": mean(rs)}
    labels = complete_many(prompts, describe_model, describe_system, describe_max_tokens, extra=describe_request)
    lines = {k: [] if v.lower().startswith(no_difference.lower()) else [re.sub(r"^[\s\-\*\d\.\)]+", "", l) for l in v.split("\n") if l.strip()]
             for k, v in labels.items()}
    items = [(k, l) for k, v in lines.items() for l in v]
    ans = judge_list([{"description": l} for _, l in items], match_questions, match_model, match_concurrency, jev_retry_seconds)
    score = {k: {q: 0.0 for q in match_questions} for k in labels}
    for (k, _), a in zip(items, ans):
        for q in match_questions:
            score[k][q] = max(score[k][q], a[q].noul)
    dump(out, [{**meta[k], "label": labels[k], "lines": lines[k], **score[k]} for k in labels])
    cells = defaultdict(list)
    for r in load(out):
        cells[r["step"], r["direction"], r["index"]].append(r)
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "index", "level", "draws", "no_difference", *match_questions])
        w.writerows([*k, v[0]["level"], len(v), sum(not r["lines"] for r in v), *[sum(r[q] > threshold for r in v) for q in match_questions]]
                    for k, v in sorted(cells.items()))


def judge(log_path, gen_dir, families, n_tasks, describe_model, describe_system, describe_request, describe_max_tokens, task_template,
          reply_template, match_model, match_questions, match_concurrency, jev_retry_seconds):
    """Per steered direction of `families`: describe_model sees, for the first n_tasks eval tasks, one unsteered reply (strength 0) and
    the steered replies at every strength in ascending order, and names what the direction upweights. No strength is
    chosen beforehand. A judge then answers match_questions per label (its state also holds the label of the
    same checkpoint's `grad` direction, if that family is labeled). Writes labels.jsonl (resumable) and table.csv
    (step, direction, index, the direction's share of the gradient, P(yes) per question, label)."""
    os.makedirs(log_path, exist_ok=True)
    _, tasks = _context(gen_dir)
    eig_dir = kwargs(gen_dir)["eigvecs_dir"]
    out = os.path.join(log_path, "labels.jsonl")
    done = {r["key"] for r in load(out)} if os.path.exists(out) else set()
    prompts, meta = {}, {}
    for name in _steps(gen_dir, "raw_"):
        step = int(name.split(".")[0])
        share = json.load(open(os.path.join(eig_dir, f"step_{step}", "stats.json")))["grad_share"]
        info = {(x["direction"], x["index"]): x for x in json.load(open(os.path.join(gen_dir, f"directions_{step}.json")))["directions"]}
        cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in load(os.path.join(gen_dir, f"raw_{name}")):
            cells[r["direction"], r["index"]][r["task_idx"]][r["alpha"]].append(r["text"])
        for (d, i), by_task in sorted(cells.items()):
            key = f"{name}|{d}|{i}"
            if d in families and key not in done:
                prompts[key] = "\n\n".join(task_template.format(n=n + 1, user=tasks[t][1], replies="\n\n".join(
                    reply_template.format(alpha=f"{a:g}", reply=x)
                    for a, xs in sorted({0.0: cells["none", 0][t][0.0][:1], **by_alpha}.items()) for x in xs))
                    for n, (t, by_alpha) in enumerate(sorted(by_task.items())[:n_tasks]))
                meta[key] = {"key": key, "step": step, "direction": d, "index": i, "grad_share": 1.0 if d == "grad" else info[d, i]["grad_share"] if "grad_share" in info[d, i] else share[info[d, i]["eig_rank"]]}
    labels = complete_many(prompts, describe_model, describe_system, describe_max_tokens, extra=describe_request)
    dump(out, [{**meta[k], "label": v.strip()} for k, v in labels.items()])
    rows = sorted(load(out), key=lambda r: (r["step"], r["direction"], r["index"]))
    grad = {r["step"]: r["label"] for r in rows if r["direction"] == "grad"}
    ans = judge_list([{"description": r["label"], "gradient_description": grad.get(r["step"], "")} for r in rows], match_questions,
                     match_model, match_concurrency, jev_retry_seconds)
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "index", "grad_share", *match_questions, "label"])
        for r, a in zip(rows, ans):
            w.writerow([r["step"], r["direction"], r["index"], f"{r['grad_share']:.4f}", *[f"{a[q].noul:.2f}" for q in match_questions], r["label"]])


def confusion(log_path, gen_dir, sets, n_describe, describe_model, describe_system, describe_request, describe_max_tokens, task_template,
              reply_template, match_model, match_question, match_concurrency, jev_retry_seconds):
    """Are the directions of a set told apart by their descriptions? Per checkpoint and direction, describe_model names
    what the direction upweights from the first n_describe eval tasks (one unsteered reply and one steered reply per
    strength). For every reply sample of the other tasks a judge then sees the user message, the unsteered reply and the
    steered replies at ascending strength, and picks among the descriptions of the direction's set (`sets`: name ->
    [family, first index, number]). Writes descriptions.jsonl and answers.jsonl (both resumable; answers hold the
    probability per direction of the set), summary.csv (per step and set: mean probability of the right description
    and share of samples where it is the most probable) and confusion.csv (per direction its description and the row of
    the confusion matrix)."""
    os.makedirs(log_path, exist_ok=True)
    _, tasks = _context(gen_dir)
    desc_path, ans_path = os.path.join(log_path, "descriptions.jsonl"), os.path.join(log_path, "answers.jsonl")
    desc = {r["key"]: r["label"] for r in load(desc_path)} if os.path.exists(desc_path) else {}
    done = {r["key"] for r in load(ans_path)} if os.path.exists(ans_path) else set()
    show = lambda t, pairs: task_template.format(n=1, user=tasks[t][1], replies="\n\n".join(reply_template.format(alpha=f"{a:g}", reply=x) for a, x in pairs))
    prompts, items = {}, []
    for name in _steps(gen_dir, "raw_"):
        step = int(name.split(".")[0])
        cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in load(os.path.join(gen_dir, f"raw_{name}")):
            cells[r["direction"], r["index"]][r["task_idx"]][r["alpha"]].append(r["text"])
        order = sorted(cells["none", 0])
        for s, (fam, start, n) in sets.items():
            for i in range(start, start + n):
                by_task = cells[fam, i]
                if f"{step}|{fam}|{i}" not in desc:
                    prompts[f"{step}|{fam}|{i}"] = "\n\n".join(task_template.format(n=k + 1, user=tasks[t][1], replies="\n\n".join(
                        reply_template.format(alpha=f"{a:g}", reply=xs[0])
                        for a, xs in sorted({0.0: cells["none", 0][t][0.0], **by_task[t]}.items()))) for k, t in enumerate(order[:n_describe]))
                for t in order[n_describe:]:
                    for k in range(len(by_task[t][min(by_task[t])])):
                        key = f"{step}|{s}|{i}|{t}|{k}"
                        if key not in done:
                            items.append(({"key": key, "step": step, "set": s, "index": i - start, "task_idx": t},
                                          show(t, [(0.0, cells["none", 0][t][0.0][k])] + [(a, xs[k]) for a, xs in sorted(by_task[t].items())])))
    labels = complete_many(prompts, describe_model, describe_system, describe_max_tokens, extra=describe_request)
    dump(desc_path, [{"key": k, "label": v.strip()} for k, v in labels.items()])
    desc.update({k: v.strip() for k, v in labels.items()})
    for b in range(0, len(items), 512):
        batch = items[b:b + 512]
        ans = [None] * len(batch)
        by_q = defaultdict(list)
        for j, (m, _) in enumerate(batch):
            by_q[m["step"], m["set"]].append(j)
        for (step, s), js in by_q.items():
            fam, start, n = sets[s]
            q = {"which": {**match_question, "criteria": {f"d{i}": desc[f"{step}|{fam}|{start + i}"] for i in range(n)}}}
            for j, a in zip(js, judge_list([batch[j][1] for j in js], q, match_model, match_concurrency, jev_retry_seconds)):
                ans[j] = [a["which"].probabilities[f"d{i}"] for i in range(n)]
        dump(ans_path, [{**m, "p": p} for (m, _), p in zip(batch, ans)])
    rows, mat = defaultdict(list), defaultdict(list)
    for r in load(ans_path):
        rows[r["step"], r["set"]].append((r["p"][r["index"]], max(range(len(r["p"])), key=r["p"].__getitem__) == r["index"]))
        mat[r["step"], r["set"], r["index"]].append(r["p"])
    with open(os.path.join(log_path, "confusion.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "set", "index", "description", "mean probability of each description of the set, in index order"])
        for (step, s, i), ps in sorted(mat.items()):
            w.writerow([step, s, i, desc[f"{step}|{sets[s][0]}|{sets[s][1] + i}"], *[f"{sum(c) / len(c):.3f}" for c in zip(*ps)]])
    with open(os.path.join(log_path, "summary.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "set", "n", "p_right", "top1"])
        for (step, s), v in sorted(rows.items()):
            w.writerow([step, s, len(v), f"{sum(p for p, _ in v) / len(v):.3f}", f"{sum(h for _, h in v) / len(v):.3f}"])


def mono(log_path, gen_dir, families, n_describe, describe_unsteered, max_concepts, describe_model, describe_system, describe_request, describe_max_tokens, task_template,
         reply_template, cross_offsets, match_model, match_question, match_concurrency, jev_retry_seconds):
    """Does a direction do one describable thing? Per checkpoint and direction of `families`, describe_model names the one
    thing the direction upweights from the first n_describe eval tasks (describe_unsteered unsteered replies and one
    steered reply per strength). On the other tasks a judge answers match_question (a choice) about the description and an exchange: the user
    message, an unsteered reply and either the steered replies of one sample at ascending strength (`steered`),
    further unsteered replies in their place (`null`, one per task) or the steered replies of another direction of the
    family (`cross`, one per task and entry o of cross_offsets: direction index + o). Writes descriptions.jsonl and answers.jsonl (both
    resumable; the probability of every choice), table.csv (per direction: the mean probability of every choice on
    steered, null and cross exchanges) and summary.csv (per step and family: the means over directions).
    max_concepts > 1: describe_model may list further distinct things the direction does, one per line. Each is judged on
    the steered and null exchanges; n_concepts is the number of lines and detect_other the largest
    P(all) + P(part), steered minus null, among the further lines (0 if there is none)."""
    os.makedirs(log_path, exist_ok=True)
    _, tasks = _context(gen_dir)
    desc_path, ans_path = os.path.join(log_path, "descriptions.jsonl"), os.path.join(log_path, "answers.jsonl")
    desc = {r["key"]: r["label"] for r in load(desc_path)} if os.path.exists(desc_path) else {}
    done = {r["key"] for r in load(ans_path)} if os.path.exists(ans_path) else set()
    show = lambda t, pairs: task_template.format(n=1, user=tasks[t][1], replies="\n\n".join(reply_template.format(alpha=f"{a:g}", reply=x) for a, x in pairs))
    prompts, items, meta = {}, [], {}
    for name in _steps(gen_dir, "raw_"):
        step = int(name.split(".")[0])
        meta.update({(step, x["direction"], x["index"]): x for x in json.load(open(os.path.join(gen_dir, f"directions_{step}.json")))["directions"]})
        cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in load(os.path.join(gen_dir, f"raw_{name}")):
            cells[r["direction"], r["index"]][r["task_idx"]][r["alpha"]].append(r["text"])
        order, none = sorted(cells["none", 0]), cells["none", 0]
        for fam, i in sorted(k for k in cells if k[0] in families):
            by_task = cells[fam, i]
            if f"{step}|{fam}|{i}" not in desc:
                prompts[f"{step}|{fam}|{i}"] = "\n\n".join(task_template.format(n=k + 1, user=tasks[t][1], replies="\n\n".join(
                    reply_template.format(alpha=f"{a:g}", reply=x)
                    for a, xs in sorted({0.0: none[t][0.0][:describe_unsteered], **{a: xs[:1] for a, xs in by_task[t].items()}}.items()) for x in xs))
                    for k, t in enumerate(order[:n_describe]))
            for t in order[n_describe:]:
                alphas = sorted(by_task[t])
                exchanges = [("steered", k, [(0.0, none[t][0.0][k])] + [(a, by_task[t][a][k]) for a in alphas]) for k in range(len(by_task[t][alphas[0]]))]
                exchanges.append(("null", 0, [(0.0, none[t][0.0][i % 2])] + [(a, none[t][0.0][2 + (i + j) % (len(none[t][0.0]) - 2)]) for j, a in enumerate(alphas)]))
                for k, o in enumerate(cross_offsets):
                    nxt = cells[fam, (i + o) % sum(k[0] == fam for k in cells)][t]
                    exchanges.append(("cross", k, [(0.0, none[t][0.0][0])] + [(a, nxt[a][0]) for a in alphas]))
                for kind, k, pairs in exchanges:
                    items.append(({"key": f"{step}|{fam}|{i}|{t}|{kind}|{k}", "step": step, "direction": fam, "index": i, "task_idx": t, "kind": kind}, show(t, pairs)))
    labels = complete_many(prompts, describe_model, describe_system, describe_max_tokens, extra=describe_request)
    dump(desc_path, [{"key": k, "label": v.strip()} for k, v in labels.items()])
    desc.update({k: v.strip() for k, v in labels.items()})
    desc = {k: [l.strip() for l in v.split("\n") if l.strip()][:max_concepts] for k, v in desc.items()}
    # the first line is judged on all exchanges, further lines (other things the direction does) on steered and null ones
    items = [({**m, "key": m["key"] + (f"|c{c}" if c else ""), "concept": c}, x) for m, x in items
             for c in range(len(desc[f"{m['step']}|{m['direction']}|{m['index']}"])) if c == 0 or m["kind"] != "cross"]
    items = [(m, x) for m, x in items if m["key"] not in done]
    for b in range(0, len(items), 512):
        batch = items[b:b + 512]
        ans = judge_list([{"description": desc[f"{m['step']}|{m['direction']}|{m['index']}"][m["concept"]], "exchange": x} for m, x in batch], {"fit": match_question},
                         match_model, match_concurrency, jev_retry_seconds)
        dump(ans_path, [{**m, **a["fit"].probabilities} for (m, _), a in zip(batch, ans)])
    cells = defaultdict(lambda: defaultdict(list))
    extra = defaultdict(lambda: defaultdict(list))
    for r in load(ans_path):
        if r.get("concept"):
            extra[r["step"], r["direction"], r["index"], r["concept"]][r["kind"]].append(r["all"] + r["part"])
            continue
        for q in match_question["criteria"]:
            cells[r["step"], r["direction"], r["index"]][q, r["kind"]].append(r[q])
    cols = [(q, kind) for kind in ("steered", "null", "cross") for q in match_question["criteria"]]
    mean = lambda v: sum(v) / len(v)
    fams = defaultdict(list)
    with open(os.path.join(log_path, "table.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "index", "grad_share", *[f"{q}_{kind}" for q, kind in cols], "n_concepts", "detect_other", "description"])
        for (step, fam, i), v in sorted(cells.items()):
            d = desc[f"{step}|{fam}|{i}"]
            other = max([mean(extra[step, fam, i, c]["steered"]) - mean(extra[step, fam, i, c]["null"]) for c in range(1, len(d))], default=0.0)
            row = [*[mean(v[c]) for c in cols], len(d), other]
            fams[step, fam].append(row)
            w.writerow([step, fam, i, f"{meta[step, fam, i].get('grad_share', float('nan')):.4f}", *[f"{x:.3f}" for x in row], " / ".join(d)])
    with open(os.path.join(log_path, "summary.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "direction", "n", *[f"{q}_{kind}" for q, kind in cols], "n_concepts", "detect_other"])
        for (step, fam), rows in sorted(fams.items()):
            w.writerow([step, fam, len(rows), *[f"{mean(c):.3f}" for c in zip(*rows)]])
