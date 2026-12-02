"""Compare saved Microduck policies under a fixed forward command, without training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import warp as wp

# Set before importing modules that define Warp kernels, as in Isaac Lab's agents.
wp.config.enable_backward = False

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation
from isaaclab.utils import to_dict
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab_rl.entrypoints.common import close_env, set_hydra_args
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401: registers the task
from isaaclab_tasks.utils import resolve_task_config


TASK = "IsaacContrib-Velocity-Flat-MicroDuck"
MATERIALS = Path(__file__).resolve().parents[1]


def summarize(rows: list[dict]) -> dict:
    return {
        "trials": len(rows),
        "mean_observed_first_episode_s": fmean(row["observed_seconds"] for row in rows),
        "no_fall_completion_fraction": fmean(row["completed_without_fall"] for row in rows),
        "fall_fraction": fmean(row["fell_over"] for row in rows),
        "nan_fraction": fmean(row["nan_state"] for row in rows),
        "mean_body_forward_speed_m_s": fmean(row["mean_body_forward_speed_m_s"] for row in rows),
        "mean_horizontal_tracking_error_m_s": fmean(row["mean_horizontal_tracking_error_m_s"] for row in rows),
        "mean_heading_forward_speed_m_s": fmean(row["mean_heading_forward_speed_m_s"] for row in rows),
        "mean_heading_horizontal_tracking_error_m_s": fmean(row["mean_heading_horizontal_tracking_error_m_s"] for row in rows),
        "mean_abs_yaw_rate_rad_s": fmean(row["mean_abs_yaw_rate_rad_s"] for row in rows),
        "mean_abs_world_yaw_rate_rad_s": fmean(row["mean_abs_world_yaw_rate_rad_s"] for row in rows),
        "mean_integrated_forward_distance_m": fmean(row["integrated_forward_distance_m"] for row in rows),
        "mean_net_forward_displacement_m": fmean(row["net_forward_displacement_m"] for row in rows),
    }


def evaluate_case(
    checkpoint: Path, seed: int, args: argparse.Namespace, *, policy=None, record_foot_contact: bool = False,
    record_physics_contacts: bool = False,
) -> tuple[list[dict], dict]:
    # Optional control diagnostics are used by evaluate_controls.py. Defaults keep
    # the original fixed-forward protocol and sampling rules unchanged.
    target_yaw_rate = getattr(args, "yaw_rate", 0.0)
    diagnostics = getattr(args, "diagnostics", False)
    heading_hold = getattr(args, "heading_hold", False)
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = seed
    env_cfg.sim.device = args.device
    env_cfg.sim.visualizer_cfgs = []
    env_cfg.curriculum = None

    command = env_cfg.commands.base_velocity
    command.heading_command = False
    command.rel_standing_envs = 0.0
    command.rel_forward_envs = 0.0
    command.rel_turn_in_place_envs = 0.0
    command.forward_min_speed = args.speed
    command.resampling_time_range = (args.seconds + 1.0, args.seconds + 1.0)
    command.ranges.lin_vel_x = (args.speed, args.speed)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (target_yaw_rate, target_yaw_rate)
    command.debug_vis = False
    if heading_hold:
        from microduck_project_control import StraightLineVelocityCommand

        command.class_type = StraightLineVelocityCommand
    env_cfg.commands.head_pose.ranges = tuple((0.0, 0.0) for _ in range(4))
    env_cfg.commands.body_pose.ranges = tuple((0.0, 0.0) for _ in range(6))
    agent_cfg.device = args.device
    agent_cfg.seed = seed
    if args.seconds > env_cfg.episode_length_s:
        raise ValueError(f"Test horizon exceeds the task's {env_cfg.episode_length_s}s episode limit")

    torch.manual_seed(seed)
    with launch_simulation(env_cfg):
        raw_env = gym.make(TASK, cfg=env_cfg)
        env = None
        original_scene_update = None
        try:
            env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
            base = env.unwrapped
            if heading_hold:
                base.command_manager.get_term("base_velocity").enable_heading_hold()
            robot = base.scene["robot"]
            if record_foot_contact or record_physics_contacts:
                contact_sensor = base.scene.sensors["contact_forces"]
                foot_ids, _ = contact_sensor.find_sensors(["ankle_left", "ankle_right"], preserve_order=True)
                foot_traces = [[] for _ in range(env.num_envs)]

                def read_feet(heading_velocity):
                    forces = contact_sensor.data.net_forces_w.torch[:, foot_ids]
                    loads = torch.linalg.vector_norm(forces, dim=-1)
                    return torch.cat((heading_velocity[:, :1], loads), dim=-1)
            if policy is None:
                runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=args.device)
                runner.load(str(checkpoint), map_location=args.device)
                policy = runner.get_inference_policy(device=args.device)
            obs = env.get_observations()
            dt = base.step_dt
            max_steps = math.ceil(args.seconds / dt)
            count = env.num_envs
            device = env.device
            sample_dt = dt
            if record_physics_contacts:
                sample_dt = base.physics_dt
                substeps = env_cfg.decimation
                # Newton normally reports contact only at the end of its bundled step.
                # Unbundle the physics calls while leaving one action per env.step().
                backend = base.sim.backend_manager
                base._handle_physics_actions()
                if base._physics_handles_decimation:
                    backend.set_decimation(1)
                    base._physics_handles_decimation = False
                original_scene_update = base.scene.update
                substep_readings = []

                def sample_after_update(dt):
                    original_scene_update(dt)
                    if not math.isclose(dt, sample_dt):
                        raise RuntimeError(f"Expected a {sample_dt:g}s physics step, got {dt:g}s")
                    heading_velocity = quat_apply_inverse(
                        yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_link_lin_vel_w.torch
                    )
                    substep_readings.append(read_feet(heading_velocity))

                base.scene.update = sample_after_update

            active = torch.ones(count, device=device, dtype=torch.bool)
            steps = torch.zeros(count, device=device, dtype=torch.int32)
            fell = torch.zeros_like(active)
            nan = torch.zeros_like(active)
            timed_out = torch.zeros_like(active)
            vx_sum = torch.zeros(count, device=device)
            error_sum = torch.zeros_like(vx_sum)
            heading_vx_sum = torch.zeros_like(vx_sum)
            heading_error_sum = torch.zeros_like(vx_sum)
            yaw_sum = torch.zeros_like(vx_sum)
            world_yaw_sum = torch.zeros_like(vx_sum)
            distance_sum = torch.zeros_like(vx_sum)
            max_command_error = torch.zeros((), device=device)
            expected = torch.tensor([args.speed, 0.0, target_yaw_rate], device=device)
            fixed_command_width = 2 if heading_hold else 3
            unit_x = torch.zeros((count, 3), device=device)
            unit_x[:, 0] = 1.0
            initial_forward_w = quat_apply(yaw_quat(robot.data.root_link_quat_w.torch.clone()), unit_x)
            initial_position_w = robot.data.root_link_pos_w.torch.clone()
            last_position_w = initial_position_w.clone()

            if diagnostics:
                initial_left_w = torch.stack(
                    (-initial_forward_w[:, 1], initial_forward_w[:, 0], torch.zeros(count, device=device)), dim=-1
                )
                previous_yaw = torch.atan2(initial_forward_w[:, 1], initial_forward_w[:, 0])
                relative_yaw = torch.zeros_like(vx_sum)
                max_abs_relative_yaw = torch.zeros_like(vx_sum)
                signed_world_yaw_sum = torch.zeros_like(vx_sum)
                yaw_error_sum = torch.zeros_like(vx_sum)
                path_length = torch.zeros_like(vx_sum)
                trajectories = [[] for _ in range(count)]
                trajectory_stride = max(1, round(args.trajectory_interval / dt))

            with torch.inference_mode():
                for step_index in range(max_steps):
                    # Sample before step(): done environments are automatically reset inside step().
                    actual_command = base.command_manager.get_command("base_velocity")
                    command_error = (actual_command[:, :fixed_command_width] - expected[:fixed_command_width]).abs().max()
                    max_command_error = torch.maximum(max_command_error, command_error)
                    velocity_b = robot.data.root_lin_vel_b.torch
                    velocity_w = robot.data.root_link_lin_vel_w.torch
                    velocity_heading = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w.torch), velocity_w)
                    yaw_rate = robot.data.root_ang_vel_b.torch[:, 2]
                    world_yaw_rate = robot.data.root_link_ang_vel_w.torch[:, 2]
                    if not bool(torch.isfinite(velocity_b[active]).all().item()):
                        raise RuntimeError("Non-finite velocity in an active trial")
                    if record_foot_contact and not record_physics_contacts and step_index > 0:
                        # Skip the reset frame and collect velocity and forces at the same instant.
                        readings = read_feet(velocity_heading).cpu().tolist()
                        for index, is_active in enumerate(active.cpu().tolist()):
                            if is_active:
                                foot_traces[index].append((step_index * dt, *readings[index]))
                    zeros = torch.zeros_like(vx_sum)
                    vx_sum += torch.where(active, velocity_b[:, 0], zeros)
                    horizontal_error = torch.linalg.vector_norm(velocity_b[:, :2] - expected[:2], dim=-1)
                    error_sum += torch.where(active, horizontal_error, zeros)
                    heading_vx_sum += torch.where(active, velocity_heading[:, 0], zeros)
                    heading_error = torch.linalg.vector_norm(velocity_heading[:, :2] - expected[:2], dim=-1)
                    heading_error_sum += torch.where(active, heading_error, zeros)
                    yaw_sum += torch.where(active, yaw_rate.abs(), zeros)
                    world_yaw_sum += torch.where(active, world_yaw_rate.abs(), zeros)
                    forward_speed_w = (velocity_w * initial_forward_w).sum(dim=-1)
                    distance_sum += torch.where(active, forward_speed_w * dt, zeros)
                    if diagnostics:
                        position_w = robot.data.root_link_pos_w.torch
                        heading_w = quat_apply(yaw_quat(robot.data.root_link_quat_w.torch), unit_x)
                        current_yaw = torch.atan2(heading_w[:, 1], heading_w[:, 0])
                        # Unwrap each control step so multi-revolution turns do not
                        # jump from +pi to -pi. Never include auto-reset jumps.
                        yaw_delta = torch.atan2(
                            torch.sin(current_yaw - previous_yaw), torch.cos(current_yaw - previous_yaw)
                        )
                        relative_yaw += torch.where(active, yaw_delta, zeros)
                        previous_yaw = torch.where(active, current_yaw, previous_yaw)
                        max_abs_relative_yaw = torch.maximum(max_abs_relative_yaw, relative_yaw.abs())
                        signed_world_yaw_sum += torch.where(active, world_yaw_rate, zeros)
                        yaw_error_sum += torch.where(active, (world_yaw_rate - target_yaw_rate).abs(), zeros)
                        position_delta = torch.linalg.vector_norm((position_w - last_position_w)[:, :2], dim=-1)
                        path_length += torch.where(active, position_delta, zeros)
                        if step_index % trajectory_stride == 0 or step_index == max_steps - 1:
                            offset_w = position_w - initial_position_w
                            snapshot = torch.stack(
                                ((offset_w * initial_forward_w).sum(-1),
                                 (offset_w * initial_left_w).sum(-1), relative_yaw), dim=-1
                            ).cpu().tolist()
                            for index, is_active in enumerate(active.cpu().tolist()):
                                if is_active:
                                    x, y, heading = snapshot[index]
                                    trajectories[index].append({
                                        "time_s": step_index * dt,
                                        "forward_m": x,
                                        "left_m": y,
                                        "heading_change_rad": heading,
                                    })
                    last_position_w = torch.where(active[:, None], robot.data.root_link_pos_w.torch, last_position_w)
                    steps += active.to(steps.dtype)

                    if record_physics_contacts:
                        substep_readings.clear()
                    obs, _, dones, _ = env.step(policy(obs))
                    ended = active & dones.bool()
                    fell |= ended & base.termination_manager.get_term("fell_over")
                    nan |= ended & base.termination_manager.get_term("nan_state")
                    timed_out |= ended & base.termination_manager.get_term("time_out")
                    active &= ~ended
                    if record_physics_contacts:
                        if len(substep_readings) != substeps:
                            raise RuntimeError(f"Expected {substeps} physics readings, got {len(substep_readings)}")
                        snapshots = torch.stack(substep_readings).cpu().tolist()
                        for index, is_active in enumerate(active.cpu().tolist()):
                            if not is_active:
                                continue
                            for substep, readings in enumerate(snapshots, start=1):
                                tick = step_index * substeps + substep
                                if tick < max_steps * substeps:
                                    foot_traces[index].append((tick * sample_dt, *readings[index]))
                    policy.reset(dones)
                    if not bool(active.any().item()):
                        break

            command_error = max_command_error.item()
            if command_error > 1e-6:
                raise RuntimeError(f"The supposedly fixed command changed (max error {command_error})")
            rows = []
            net_forward_displacement = ((last_position_w - initial_position_w) * initial_forward_w).sum(dim=-1)
            for index in range(count):
                sample_count = int(steps[index].item())
                if sample_count <= 0:
                    raise RuntimeError("An evaluation trial collected no samples")
                rows.append({
                    "seed": seed,
                    "env_index": index,
                    "steps": sample_count,
                    "observed_seconds": sample_count * dt,
                    "fell_over": bool(fell[index].item()),
                    "nan_state": bool(nan[index].item()),
                    "time_out": bool(timed_out[index].item()),
                    "completed_without_fall": bool(((active | timed_out) & ~fell & ~nan)[index].item()),
                    "mean_body_forward_speed_m_s": vx_sum[index].item() / sample_count,
                    "mean_horizontal_tracking_error_m_s": error_sum[index].item() / sample_count,
                    "mean_heading_forward_speed_m_s": heading_vx_sum[index].item() / sample_count,
                    "mean_heading_horizontal_tracking_error_m_s": heading_error_sum[index].item() / sample_count,
                    "mean_abs_yaw_rate_rad_s": yaw_sum[index].item() / sample_count,
                    "mean_abs_world_yaw_rate_rad_s": world_yaw_sum[index].item() / sample_count,
                    "integrated_forward_distance_m": distance_sum[index].item(),
                    "net_forward_displacement_m": net_forward_displacement[index].item(),
                })
                if record_foot_contact or record_physics_contacts:
                    rows[-1]["foot_contact_trace"] = foot_traces[index]
                if diagnostics:
                    offset_w = last_position_w[index] - initial_position_w[index]
                    left_displacement = (offset_w * initial_left_w[index]).sum().item()
                    endpoint_time = (sample_count - 1) * dt
                    endpoint = {
                        "time_s": endpoint_time,
                        "forward_m": net_forward_displacement[index].item(),
                        "left_m": left_displacement,
                        "heading_change_rad": relative_yaw[index].item(),
                    }
                    if not trajectories[index] or abs(trajectories[index][-1]["time_s"] - endpoint_time) > 1e-8:
                        trajectories[index].append(endpoint)
                    rows[-1].update({
                        "mean_world_yaw_rate_rad_s": signed_world_yaw_sum[index].item() / sample_count,
                        "mean_abs_yaw_tracking_error_rad_s": yaw_error_sum[index].item() / sample_count,
                        "net_heading_change_rad": relative_yaw[index].item(),
                        "max_abs_heading_change_rad": max_abs_relative_yaw[index].item(),
                        "net_lateral_displacement_m": left_displacement,
                        "net_horizontal_displacement_m": torch.linalg.vector_norm(offset_w[:2]).item(),
                        "horizontal_path_length_m": path_length[index].item(),
                        "trajectory": trajectories[index],
                    })
            checks = {"step_dt": dt, "max_command_error": command_error}
            if record_foot_contact or record_physics_contacts:
                checks["contact_sample_dt"] = sample_dt
            return rows, checks
        finally:
            if original_scene_update is not None:
                base.scene.update = original_scene_update
            close_env(env if env is not None else raw_env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True,
                        help="Path to a trusted RSL-RL checkpoint. Repeat to compare models.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=MATERIALS / "reports/fixed-forward-evaluation.json")
    args = parser.parse_args()
    if args.num_envs < 1 or not 0 < args.seconds <= 20 or not math.isfinite(args.speed):
        parser.error("Use num-envs >= 1, 0 < seconds <= 20 and a finite speed")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Evaluation seeds must be unique")
    for checkpoint in args.checkpoint:
        if not checkpoint.is_file():
            parser.error(f"Missing checkpoint: {checkpoint}")

    # Our arguments belong to this script, not to Isaac Lab's Hydra overrides.
    set_hydra_args([])
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": False,
        "measurement_version": 2,
        "task": TASK,
        "software": {
            "torch_version": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "warp_version": wp.__version__,
            "device": args.device,
        },
        "settings": {
            "num_envs_per_seed": args.num_envs,
            "seeds": args.seeds,
            "horizon_seconds": args.seconds,
            "command_body_velocity": [args.speed, 0.0, 0.0],
            "head_pose_command": "zero",
            "body_pose_command": "zero",
            "play_mode": True,
            "curriculum": False,
            "note": "Play mode disables observation-group corruption and interval pushes; other actuator and domain randomizations remain enabled.",
        },
        "measurement": {
            "episode_rule": "Only the first episode of each environment is counted; auto-reset episodes are ignored.",
            "samples": "Velocity is sampled immediately before each control step, including the transition that ends a trial.",
            "distance": "Left-Riemann integral of root-link world velocity projected onto the initial yaw heading; not total path length.",
            "net_displacement": "Root-link position change projected onto the initial yaw heading; endpoint sampled immediately before the last counted control step, excluding at most one control period.",
            "velocity_frames": "Body-frame velocity is retained for compatibility; heading-frame root-link velocity and world Z angular velocity match the task's tracking reward frames.",
            "aggregation": "Equal weight per first-episode trial. Observed durations are capped at the horizon and include failures.",
        },
        "models": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, checkpoint in enumerate(args.checkpoint, start=1):
        label = f"{index}-{checkpoint.stem}"
        result = {
            "checkpoint": checkpoint.name,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "trials": [],
            "case_checks": [],
        }
        report["models"][label] = result
        for seed in args.seeds:
            print(f"[EVAL] {label}: seed={seed}, envs={args.num_envs}, horizon={args.seconds}s", flush=True)
            rows, check = evaluate_case(checkpoint, seed, args)
            result["trials"].extend(rows)
            result["case_checks"].append({"seed": seed, **check})
            result["summary"] = summarize(result["trials"])
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[EVAL] Completed {label} seed={seed}: {json.dumps(summarize(rows))}", flush=True)
    report["complete"] = True
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n[EVAL] Final summaries:")
    for label, result in report["models"].items():
        print(f"{label}: {json.dumps(result['summary'])}")
    print(f"[EVAL] Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
