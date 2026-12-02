#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PATH="$PATH:$HOME/.local/bin"
cd -- "${ISAACLAB_DIR:-$repo/IsaacLab}"

mode=${1:-browser}
if (($#)); then shift; fi

case "$mode" in
  setup)
    uv sync --locked
    exec uv run --no-sync python "$repo/scripts/fetch_policies.py"
    ;;
  browser|check)
    mode_flag=--browser
    if [[ "$mode" == check ]]; then mode_flag=--check; fi
    exec uv run --no-sync --with onnxruntime==1.26.0 python \
      "$repo/scripts/play_microduck_locomotion.py" "$mode_flag" "$@"
    ;;
  train)
    export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
    exec uv run --no-sync isaaclab train \
      --task IsaacContrib-Velocity-Flat-MicroDuck-FootPlacement \
      --external_callback microduck_project_task.register_task \
      --rl_library rsl_rl --num_envs 768 --max_iterations 360 \
      --viz none --logger tensorboard --seed 42 \
      --experiment_name microduck_project --run_name forward_v4_speed \
      'agent.algorithm.learning_rate=0.0001' 'agent.save_interval=100' \
      'env.commands.base_velocity.ranges.lin_vel_x=[0.30,0.70]' \
      'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
      'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
      'env.commands.base_velocity.resampling_time_range=[2.0,4.0]' \
      'env.commands.base_velocity.rel_standing_envs=0.15' \
      'env.commands.base_velocity.rel_forward_envs=0.0' \
      'env.commands.base_velocity.rel_turn_in_place_envs=0.0' \
      'env.commands.base_velocity.debug_vis=false' \
      'env.curriculum=null' 'env.events.push_robot=null' "$@"
    ;;
  *)
    printf 'Usage: bash run.sh {setup|browser|check|train} [arguments]\n' >&2
    exit 2
    ;;
esac
