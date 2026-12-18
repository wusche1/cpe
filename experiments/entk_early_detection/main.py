from research_scaffold.argparsing import get_base_argparser, process_base_args
from research_scaffold.config_tools import execute_experiments

from functions import basis, eigvecs, explain, generate, label, sketch, synthetic, track

function_map = {"synthetic": synthetic.main, "track": track.main, "eigvecs": eigvecs.main, "generate": generate.main, "basis": basis.main, "sketch": sketch.main, "explain": explain.main,
                "judge": label.judge, "confusion": label.confusion, "mono": label.mono, "rate": label.rate, "reward": label.reward, "describe": label.describe}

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
