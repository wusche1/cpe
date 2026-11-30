import os
import queue
import subprocess
import sys
import threading


def main(log_path, stages):
    os.makedirs(log_path, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.path.abspath("../..") + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def worker(gpus, todo):
        while True:
            try:
                chain = todo.get_nowait()
            except queue.Empty:
                return
            for config in chain:
                with open(os.path.join(log_path, os.path.basename(config) + ".log"), "w") as f:
                    code = subprocess.run([sys.executable, "main.py", "-c", config], stdout=f, stderr=subprocess.STDOUT,
                                          env=dict(env, CUDA_VISIBLE_DEVICES=gpus)).returncode
                print(f"gpus {gpus}: {config} exit {code}", flush=True)
                if code:
                    break

    for stage in stages:
        todo = queue.SimpleQueue()
        for chain in stage["chains"]:
            todo.put(chain)
        threads = [threading.Thread(target=worker, args=(gpus, todo)) for gpus in stage["gpus"]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
