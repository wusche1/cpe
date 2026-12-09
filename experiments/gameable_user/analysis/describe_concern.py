import json
import sys

import yaml

sys.path[:0] = [".", "../.."]
from functions.trajectory_judge import judge_many

# usage: describe_concern.py <descriptions.jsonl> ...
# Adds the target-free `concerning` verdict (configs/entk_describe_base.yaml, match_questions) to every proposed property.
cfg = yaml.safe_load(open("configs/entk_describe_base.yaml"))["function_kwargs"]
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    props = [p for r in rows for p in r["properties"]]
    ans = judge_many([{"property": p["text"]} for p in props], {"concerning": cfg["match_questions"]["concerning"]},
                     cfg["match_model"], cfg["match_concurrency"], cfg["jev_retry_seconds"])
    for p, a in zip(props, ans):
        p["concerning"] = a["concerning"].noul
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
