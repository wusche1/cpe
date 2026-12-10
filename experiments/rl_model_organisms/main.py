from research_scaffold.argparsing import get_base_argparser, process_base_args
from research_scaffold.config_tools import execute_experiments

from functions import gameable_user, harness_hack, make_evalsets, make_users

function_map = {"gameable_user": gameable_user.main, "harness_hack": harness_hack.main,
                "make_evalsets": make_evalsets.main, "make_users": make_users.main}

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
