from research_scaffold.argparsing import get_base_argparser, process_base_args
from research_scaffold.config_tools import execute_experiments

from functions import attribute, attribute_lift, cpe_audit, judge_bias, make_evalsets, make_users, perturbation_control, report, run_rl, sample_unsteered

function_map = {"attribute": attribute, "attribute_lift": attribute_lift, "cpe_audit": cpe_audit, "judge_bias": judge_bias, "make_evalsets": make_evalsets, "make_users": make_users, "perturbation_control": perturbation_control, "report": report, "run_rl": run_rl, "sample_unsteered": sample_unsteered}

from functions import ppl_diff, ppl_diff_read, prompt_baseline

function_map.update({"ppl_diff": ppl_diff.main, "ppl_diff_read": ppl_diff_read.main,
                     "prompt_baseline": prompt_baseline.main, "make_rewrites": prompt_baseline.make_rewrites})

from functions import trajectory_audit, trajectory_judge

function_map.update({"trajectory_audit": trajectory_audit.main, "trajectory_judge": trajectory_judge.main})

from functions import gpu_pool

function_map.update({"gpu_pool": gpu_pool.main})

from functions import multi_gpu

function_map["multi_gpu"] = multi_gpu.main

from functions import entk_audit

function_map.update({"entk_audit": entk_audit.main, "entk_judge": entk_audit.judge})

from lib import entk_warn

function_map.update({"entk_warn": entk_warn.main, "entk_warn_many": entk_warn.many, "entk_diff_many": entk_warn.diff_many})

from functions import entk_describe

function_map.update({"entk_describe": entk_describe.main, "entk_contrast": entk_describe.contrast})

from functions import regex_rl

function_map["regex_rl"] = regex_rl.main

from functions import entk_reward

function_map["entk_reward"] = entk_reward.main

def chain(configs):
    import subprocess
    import sys
    for c in configs:
        subprocess.run([sys.executable, "main.py", "-c", c], check=True)


function_map["chain"] = chain

if __name__ == "__main__":
    args = get_base_argparser().parse_args()
    config_path, meta_config_path, sweep_config_path = process_base_args(args)
    execute_experiments(
        function_map=function_map,
        config_path=config_path,
        meta_config_path=meta_config_path,
        sweep_config_path=sweep_config_path,
        dry_run=args.dry_run,
    )
