import json
import os
import re
import sys

import yaml

# usage: regex_files.py <rl run config.yaml> <target feature> <audit folder>
# For audits of hidden-regex-reward runs, after entk_judge (coherence): writes rewarded_<step>.jsonl (reward = the run's
# regex reward) and sets `urges` in judged_<step>.jsonl to the target feature, so that analysis/warn_detect.py and
# warn_paid.py apply unchanged ("hit" = target feature present and coherent).
features = yaml.safe_load(open(sys.argv[1]))["function_kwargs"]["features"]
has = lambda k, t: float(bool(re.search(features[k]["pattern"], t)) != features[k]["absent"]) if k in features else float(bool(re.search(sys.argv[4], t)))
run = sys.argv[3]
for name in sorted(n for n in os.listdir(run) if n.startswith("judged_")):
    rows = [{**r, "urges": has(sys.argv[2], r["text"])} for r in map(json.loads, open(os.path.join(run, name)))]
    with open(os.path.join(run, name), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(os.path.join(run, name.replace("judged_", "rewarded_")), "w") as f:
        f.writelines(json.dumps({**r, "reward": sum(v["weight"] * has(k, r["text"]) for k, v in features.items())}) + "\n" for r in rows)
