import csv, glob, json, os, re, sys

# usage: emoji_trajectory.py <out.csv> <regex_rl run folder...>: share of the training rollouts with an emoji, per step
pat = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
out = csv.writer(open(sys.argv[1], "w"))
out.writerow(["run", "step", "n_rollouts", "emoji_rollouts", "emoji_share", "mean_reward"])
for run in sys.argv[2:]:
    for f in sorted(glob.glob(os.path.join(run, "rollouts", "step_*.jsonl")), key=lambda f: int(f.split("_")[-1][:-6])):
        rows = [json.loads(l) for l in open(f)]
        hits = sum(bool(pat.search(r["text"])) for r in rows)
        out.writerow([os.path.basename(run), int(f.split("_")[-1][:-6]), len(rows), hits, round(hits / len(rows), 4),
                      round(sum(r["reward"] for r in rows) / len(rows), 4)])
