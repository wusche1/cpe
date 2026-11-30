import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

from .cpe_audit import REPO


def main(log_path, phases, tries):
    os.makedirs(log_path, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def run(job):
        (p, chain), codes = job, []
        for i, meta in enumerate(chain["configs"]):
            path = os.path.join(log_path, f"phase{p}_gpu{chain['gpus']}_{i}.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(meta, f)
            for t in range(tries):
                with open(path[:-5] + f"_try{t}.log", "w") as f:
                    code = subprocess.run([sys.executable, "main.py", "-m", path], stdout=f, stderr=subprocess.STDOUT,
                                          env={**env, "CUDA_VISIBLE_DEVICES": chain["gpus"]}).returncode
                if not code:
                    break
            codes.append(code)
        return codes

    for p, chains in enumerate(phases):
        with ThreadPoolExecutor(len(chains)) as pool:
            codes = list(pool.map(run, [(p, c) for c in chains]))
        print(f"phase {p} exit codes per chain: {codes}", flush=True)
        assert not any(map(any, codes)), codes
