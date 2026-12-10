#!/bin/bash
# A persistent GPU box (SkyPilot cluster $DEV_CLUSTER, default rl-steer-dev): no spin-up per run.
#   deploy/dev.sh push <path>                 copy a folder (e.g. an RL run's results) to the box, same repo-relative path
#   deploy/dev.sh run <experiment> <config>   sync the code, run `python main.py -c <config>` in experiments/<experiment>
#                                             on the box, then copy that experiment's results back
#   deploy/dev.sh ssh [command]               shell on the box
set -e
C=${DEV_CLUSTER:-rl-steer-dev}
SSH="ssh -F $HOME/.sky/generated/ssh/$C"
cd "$(dirname "$0")/.."
case $1 in
  push) $SSH $C "mkdir -p ~/sky_workdir/$2" && rsync -a --info=progress2 -e "$SSH" "$2/" "$C:sky_workdir/$2/" ;;
  ssh) shift; $SSH $C "$@" ;;
  run)
    rsync -a --delete -e "$SSH" --exclude results --exclude tmp --exclude __pycache__ lib experiments deploy pyproject.toml uv.lock "$C:sky_workdir/"
    $SSH $C "JEV_API_KEY=$JEV_API_KEY HF_TOKEN=$HF_TOKEN OPEN_ROUTER_API_KEY=$OPEN_ROUTER_API_KEY WANDB_API_KEY=$WANDB_API_KEY bash -s" <<E
cd ~/sky_workdir && source .venv/bin/activate && ulimit -n 65535
export PYTHONPATH=\$PWD HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1
cd experiments/$2 && python main.py -c $3
E
    rsync -a -e "$SSH" "$C:sky_workdir/experiments/$2/results/" "experiments/$2/results/" ;;
esac
