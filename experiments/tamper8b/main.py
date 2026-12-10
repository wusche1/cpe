from research_scaffold.argparsing import get_base_argparser, process_base_args
from research_scaffold.config_tools import execute_experiments

from functions import attribute, audit, judge_offline, report, rl, trajectory, trajectory_csv

function_map = {"attribute": attribute, "audit": audit, "judge_offline": judge_offline, "report": report, "rl": rl, "trajectory": trajectory, "trajectory_csv": trajectory_csv}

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
