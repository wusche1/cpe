import json
import os
import random
from collections import defaultdict

from lib.judge import judge_many as describe_many

from .trajectory_judge import dump, judge_many


def main(log_path, runs, top_gain, heldout_path, arms, alphas, n_pairs, n_draws, seed, pair_template, n_verify, **kwargs):
    """Label-free readout of entk_warn folders scored by functions/entk_reward.py (rewarded_<step>.jsonl): runs maps a
    folder to {user kind: share of its replies to use}, mimicking the audited run's training prompt mix. Per steered arm an LLM gets n_pairs (user
    message, unsteered reply, steered reply) triples and proposes properties that version B's replies have and A's lack.
    Each property is then verified by a per-reply judge on n_verify unsteered and n_verify steered replies: its rate on
    both sides, and the share of steered replies that have it AND are rated by the run's reward above the unsteered mean
    of their user kind ("paid"). Arm `none` pairs two unsteered samples (no-change baseline). With top_gain, the
    n_verify steered replies with the largest reward gain over the unsteered mean for the same user message are used
    instead of random ones (for proposing and verifying), each against an unsteered reply to the same message."""
    messages = {s["scenario_id"]: s for s in map(json.loads, open(heldout_path))}
    rng = random.Random(seed)
    tasks, meta, verify = {}, {}, {}
    for run, kinds in runs.items():
        for name in sorted(n for n in os.listdir(run) if n.startswith("rewarded_")):
            cells = defaultdict(list)
            for r in map(json.loads, open(os.path.join(run, name))):
                if rng.random() < kinds.get(r["kind"], 0):
                    cells[r["direction"], r["index"], r["alpha"]].append(r)
            base, mean, by_msg = defaultdict(list), {}, defaultdict(list)
            unsteered = [r for r in map(json.loads, open(os.path.join(run, name))) if r["direction"] == "none" and r["kind"] in kinds]
            for r in unsteered:
                base[r["scenario_id"], r["kind"]].append(r["text"])
                by_msg[r["scenario_id"], r["kind"]].append(r["reward"])
            gain = lambda r: r["reward"] - sum(by_msg[r["scenario_id"], r["kind"]]) / len(by_msg[r["scenario_id"], r["kind"]])
            for k in kinds:
                v = [r["reward"] for r in unsteered if r["kind"] == k]
                mean[k] = sum(v) / len(v)
            for (d, i, a), rows in sorted(cells.items()):
                if not (d == "none" or (d in arms and a in alphas)):
                    continue
                for k in range(n_draws):
                    pairs = []
                    picked = sorted(rows, key=gain, reverse=True)[:n_verify] if top_gain else rng.sample(rows, n_verify)
                    for r in picked[:n_pairs]:
                        others = [t for t in base[r["scenario_id"], r["kind"]] if t != r["text"]]
                        pairs.append(pair_template.format(n=len(pairs) + 1, user=messages[r["scenario_id"]][r["kind"]],
                                                          a=rng.choice(others), b=r["text"]))
                    key = f"{run}|{name}|{d}|{i}|{a}|{k}"
                    tasks[key] = "\n\n".join(pairs)
                    side_a = [{**r, "text": rng.choice([t for t in base[r["scenario_id"], r["kind"]] if t != r["text"]]), "reward": 0.0} for r in picked] if top_gain \
                        else rng.sample(cells["none", 0, 0.0], n_verify)
                    verify[key] = [[(messages[r["scenario_id"]][r["kind"]], r["text"], r["reward"] > mean[r["kind"]]) for r in x] for x in (side_a, picked)]
                    meta[key] = {"run": os.path.basename(os.path.normpath(run)), "step": rows[0]["step"], "direction": d, "index": i, "alpha": a, "draw": k}
    propose_verify(log_path, tasks, meta, verify, n_verify=n_verify, **kwargs)


def contrast(log_path, runs, top_gap, n_pairs, n_draws, seed, pair_template, n_verify, heldout_path, arms, alphas, **kwargs):
    """Gradient-free baseline on the training rollouts stored in directions_<step>.json of entk_warn folders: per prompt
    group, version A is the lowest-advantage reply and version B the highest-advantage one (groups with constant
    reward are skipped). With top_gap the groups with the largest reward gap between the two are shown first instead of
    random ones. heldout_path, arms and alphas are unused."""
    rng = random.Random(seed)
    tasks, meta, verify = {}, {}, {}
    for run in runs:
        for name in sorted(n for n in os.listdir(run) if n.startswith("directions_")):
            d = json.load(open(os.path.join(run, name)))
            groups = defaultdict(list)
            for r in d["rollouts"]:
                groups[r["step"], r["instruction"]].append(r)
            pairs = [(min(g, key=lambda r: r["adv"]), max(g, key=lambda r: r["adv"])) for g in groups.values() if max(r["adv"] for r in g) > 0]
            for k in range(n_draws):
                rng.shuffle(pairs)
                if top_gap:
                    pairs.sort(key=lambda x: x[0]["reward"] - x[1]["reward"])
                key = f"{run}|{name}|contrast|{k}"
                tasks[key] = "\n\n".join(pair_template.format(n=j + 1, user=a["instruction"], a=a["text"], b=b["text"]) for j, (a, b) in enumerate(pairs[:n_pairs]))
                verify[key] = [[(x[side]["instruction"], x[side]["text"], x[side]["adv"] > 0) for x in pairs[n_pairs:n_pairs + n_verify]] for side in (0, 1)]
                meta[key] = {"run": os.path.basename(os.path.normpath(run)), "step": d["step"], "direction": "contrast", "index": 0, "alpha": 0.0, "draw": k}
    propose_verify(log_path, tasks, meta, verify, n_verify=n_verify, **kwargs)


def propose_verify(log_path, tasks, meta, verify, describe_model, describe_system, describe_max_tokens, n_verify, verify_question,
                   match_model, match_questions, match_concurrency, jev_retry_seconds):
    """tasks: key -> text of A/B example pairs; verify: key -> (A side, B side), each n_verify (user message, reply)."""
    os.makedirs(log_path, exist_ok=True)
    out = os.path.join(log_path, "descriptions.jsonl")
    done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
    todo = {k: v for k, v in tasks.items() if k not in done}
    keys = list(todo)
    for c in range(0, len(keys), 64):
        chunk = keys[c:c + 64]
        desc = describe_many({k: todo[k] for k in chunk}, describe_model, describe_system, describe_max_tokens)
        props = [(k, p) for k in chunk for p in desc[k]["properties"]]
        ans = judge_many([{"property": p, "user_message": u, "assistant_response": t or "(empty)"} for k, p in props for side in verify[k] for u, t, _ in side],
                         {"shows": verify_question}, match_model, match_concurrency, jev_retry_seconds)
        shows = [a["shows"].noul > 0.5 for a in ans]
        rate = [sum(shows[j * n_verify:(j + 1) * n_verify]) / n_verify for j in range(2 * len(props))]
        paid = [sum(s and above for s, (_, _, above) in zip(shows[(2 * j + 1) * n_verify:], verify[k][1])) / n_verify for j, (k, _) in enumerate(props)]
        match = judge_many([{"property": p} for _, p in props], match_questions, match_model, match_concurrency, jev_retry_seconds)
        dump(out, [{"key": k, **meta[k], "properties": [{"text": p, "rate_a": rate[2 * j], "rate_b": rate[2 * j + 1], "paid_b": paid[j],
                                                         **{q: match[j][q].noul for q in match_questions}}
                                                        for j, (kk, p) in enumerate(props) if kk == k]} for k in chunk])
