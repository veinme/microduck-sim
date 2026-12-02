"""Run a MicroDuck checkpoint with a following camera, speed profile, or keyboard."""

import argparse
import math
from pathlib import Path
from statistics import fmean
from time import monotonic, sleep

from evaluate_forward import (
    MATERIALS, TASK, OnPolicyRunner, RslRlVecEnvWrapper, close_env, gym,
    launch_simulation, quat_apply_inverse, resolve_task_config, set_hydra_args, to_dict, torch, yaw_quat,
)
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg
from microduck_project_control import StraightLineVelocityCommand


SPEED_PROFILE = ((2.0, 0.0), (6.0, 0.30), (10.0, 0.45), (14.0, 0.55), (18.0, 0.0))
KEYBOARD_SPEEDS = {"1": 0.30, "2": 0.45, "3": 0.55}


class ProfileVelocityCommand(StraightLineVelocityCommand):
    speed_profile = SPEED_PROFILE

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = 0.0

    def _update_command(self):
        step = self._env.episode_length_buf[0].item()
        for end_s, speed in self.speed_profile:
            if step < round(end_s / self._env.step_dt):
                self.vel_command_b[0, 0] = speed
                self.apply_heading_hold()
                return
        self.vel_command_b[0, 0] = self.speed_profile[-1][1]
        self.apply_heading_hold()


class KeyboardVelocityCommand(StraightLineVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.key_down = None
        self.speeds = KEYBOARD_SPEEDS.copy()
        self.selected_speed = self.speeds["1"]
        self.requested_speed = 0.0

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = 0.0
        self.requested_speed = 0.0

    def _update_command(self):
        if self.key_down is None:
            return
        for key, speed in self.speeds.items():
            if self.key_down(key):
                self.selected_speed = speed
                break
        self.requested_speed = self.selected_speed if self.key_down("w") else 0.0
        self.vel_command_b[0, 0] = self.requested_speed
        self.apply_heading_hold()


def follow_robot(visualizer, robot):
    x, y = robot.data.root_link_pos_w.torch[0, :2].tolist()
    visualizer.set_camera_view((x + 0.82, y + 0.63, 0.56), (x, y, 0.16))


def run_keyboard(env, visualizer, robot, policy, observations):
    base = env.unwrapped
    command = base.command_manager.get_term("base_velocity")
    command.key_down = visualizer.is_key_down
    visualizer.set_camera_keys_enabled(False)
    selected, requested = command.selected_speed, command.requested_speed
    gears = ", ".join(f"{key}={speed:.2f}" for key, speed in command.speeds.items())
    print("[KEYBOARD] Click the scene. Hold W to move, release to stop. "
          f"{gears} m/s. Close the window to exit.", flush=True)
    try:
        while visualizer.is_running():
            started = monotonic()
            follow_robot(visualizer, robot)
            observations, _, dones, _ = env.step(policy(observations))
            if dones[0].item():
                policy.reset(dones)
                print("[KEYBOARD] Episode reset.", flush=True)
            if (command.selected_speed, command.requested_speed) != (selected, requested):
                selected, requested = command.selected_speed, command.requested_speed
                print(f"[KEYBOARD] selected={selected:.2f}, target_vx={requested:.2f} m/s", flush=True)
            sleep(max(0.0, base.step_dt - (monotonic() - started)))
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--speed-profile", action="store_true", help="Stand, accelerate through three speeds, then stop")
    mode.add_argument("--keyboard", action="store_true", help="Control speed from the Newton Viewer window")
    parser.add_argument("--fast-speed", type=float, help="Add a fourth forward gear to the demo or keyboard")
    parser.add_argument("--heading-hold", action="store_true", help="Hold the line from the start of forward movement")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--require-foot-placement", action="store_true",
                        help="Qualify a project checkpoint before selecting it for keyboard playback")
    parser.add_argument("--output-dir", type=Path, default=MATERIALS / "reports" / "replays")
    args = parser.parse_args()
    if args.keyboard and args.headless:
        parser.error("--keyboard requires the viewer window")
    if args.require_foot_placement and not args.speed_profile:
        parser.error("--require-foot-placement requires --speed-profile")
    if args.heading_hold and not (args.speed_profile or args.keyboard):
        parser.error("--heading-hold requires --speed-profile or --keyboard")
    if args.fast_speed is not None and (
        not math.isfinite(args.fast_speed) or args.fast_speed <= KEYBOARD_SPEEDS["3"]
        or not (args.speed_profile or args.keyboard)
    ):
        parser.error("--fast-speed must exceed 0.55 m/s and requires --speed-profile or --keyboard")
    checkpoint = args.checkpoint
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint: {checkpoint}")
    set_hydra_args([])
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
    cfg.scene.num_envs = 1
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = "cuda:0"
    cfg.curriculum = None
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_standing_envs = cmd.rel_forward_envs = cmd.rel_turn_in_place_envs = 0.0
    cmd.ranges.lin_vel_x = (0.3, 0.3)
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (21.0, 21.0)
    cmd.debug_vis = False
    speed_profile = SPEED_PROFILE
    if args.speed_profile:
        cmd.class_type = ProfileVelocityCommand
        if args.fast_speed is not None:
            speed_profile = (*SPEED_PROFILE[:-1], (18.0, args.fast_speed), (22.0, 0.0))
            cfg.episode_length_s = 24.0
            cmd.resampling_time_range = (25.0, 25.0)
    elif args.keyboard:
        cmd.class_type = KeyboardVelocityCommand
        cfg.episode_length_s = 120.0
    cfg.commands.head_pose.ranges = ((0.0, 0.0),) * 4
    cfg.commands.body_pose.ranges = ((0.0, 0.0),) * 6
    cfg.sim.visualizer_cfgs = [] if args.headless else [VisualizerCfg(
        backend=NewtonGLBackendCfg(), window=WindowCfg(size=(960, 544)),
        eye=(0.82, 0.63, 0.56), lookat=(0.0, 0.0, 0.16), focal_length=28.0,
    )]
    # Stop one step before timeout so the video never ends with an auto-reset jump.
    control_dt = cfg.sim.dt * cfg.decimation
    steps = round(cfg.episode_length_s / control_dt) - 1
    phases = [(round(end / control_dt), vx) for end, vx in speed_profile] if args.speed_profile else [(steps, 0.30)]
    if not args.headless and not args.speed_profile and not args.keyboard:
        cfg.video_recorders = [VideoRecorderCfg(
            source="viz:newton_gl", output_dir=str(args.output_dir),
            video_length=steps, frame_stride=2, output_filename_prefix=f"{checkpoint.stem}_seed_{args.seed}_closeup",
        )]
    torch.manual_seed(args.seed)
    with launch_simulation(cfg):
        raw_env = gym.make(TASK, cfg=cfg)
        try:
            env = RslRlVecEnvWrapper(raw_env, clip_actions=agent.clip_actions)
            base = env.unwrapped
            robot = base.scene["robot"]
            if args.speed_profile:
                base.command_manager.get_term("base_velocity").speed_profile = speed_profile
                ankle_ids, _ = robot.find_bodies(["ankle_left", "ankle_right"], preserve_order=True)
                contact_sensor = base.scene.sensors["contact_forces"]
                contact_ids, _ = contact_sensor.find_sensors(["ankle_left", "ankle_right"], preserve_order=True)
            if args.heading_hold:
                base.command_manager.get_term("base_velocity").enable_heading_hold()
            visualizer = base.sim.visualizers[0] if base.sim.visualizers else None
            runner = OnPolicyRunner(env, to_dict(agent), log_dir=None, device=agent.device)
            runner.load(str(checkpoint), map_location=agent.device)
            policy = runner.get_inference_policy(device=agent.device)
            observations = env.get_observations()
            print(f"[REPLAY] {checkpoint}, seed={args.seed}", flush=True)
            steps_run = 0
            stopped = False
            qualification_failures = []
            with torch.inference_mode():
                if args.keyboard:
                    if args.fast_speed is not None:
                        base.command_manager.get_term("base_velocity").speeds["4"] = args.fast_speed
                    run_keyboard(env, visualizer, robot, policy, observations)
                    return 0
                for end_step, target_vx in phases:
                    print(f"[REPLAY] {steps_run * control_dt:.2f}s: target_vx={target_vx:.2f} m/s", flush=True)
                    speeds = []
                    ankle_leads = []
                    touchdown_leads = [[], []]
                    for _ in range(steps_run, end_step):
                        if visualizer is not None and not visualizer.is_running():
                            stopped = True
                            break
                        started = monotonic()
                        actual_command = base.command_manager.get_command("base_velocity")[0].tolist()
                        expected_command = (target_vx, 0.0) if args.heading_hold else (target_vx, 0.0, 0.0)
                        if any(abs(value - target) > 1e-6 for value, target in zip(
                            actual_command, expected_command
                        )):
                            raise RuntimeError(f"Unexpected command: {actual_command}")
                        if args.speed_profile:
                            heading = yaw_quat(robot.data.root_link_quat_w.torch)
                            heading_velocity = quat_apply_inverse(
                                heading, robot.data.root_link_lin_vel_w.torch
                            )
                            speeds.append(heading_velocity[0, 0].item())
                            if target_vx > 0:
                                positions = robot.data.body_link_pos_w.torch[:, ankle_ids]
                                lead = quat_apply_inverse(heading, positions[:, 0] - positions[:, 1])
                                ankle_leads.append(lead[0, 0].item())
                                if steps_run >= end_step - round(2.0 / control_dt):
                                    first = contact_sensor.compute_first_contact(control_dt).torch[0, contact_ids].bool()
                                    last_air = contact_sensor.data.last_air_time.torch[0, contact_ids]
                                    for side, landed in enumerate((first & (last_air >= 0.08)).tolist()):
                                        if landed:
                                            touchdown_leads[side].append(ankle_leads[-1] * (1 if side == 0 else -1))
                        if visualizer is not None:
                            follow_robot(visualizer, robot)
                        observations, _, dones, _ = env.step(policy(observations))
                        steps_run += 1
                        if dones[0].item():
                            print("[REPLAY] First episode ended", flush=True)
                            stopped = True
                            break
                        if visualizer is not None:
                            sleep(max(0.0, control_dt - (monotonic() - started)))
                    if stopped:
                        break
                    if speeds:
                        tail = speeds[-round(1.0 / control_dt):]
                        mean_speed = fmean(tail)
                        print(f"[REPLAY] target={target_vx:.2f}, last_1s_mean_vx={mean_speed:.3f} m/s", flush=True)
                        tolerance = 0.09 if target_vx > 0 else 0.035
                        if target_vx == args.fast_speed:
                            tolerance = 0.05
                        if abs(mean_speed - target_vx) > tolerance:
                            qualification_failures.append(f"{target_vx:.2f} m/s: speed tracking")
                    if ankle_leads:
                        tail_leads = ankle_leads[-round(2.0 / control_dt):]
                        left = fmean(lead > 0.002 for lead in tail_leads)
                        right = fmean(lead < -0.002 for lead in tail_leads)
                        print(f"[REPLAY] last_2s_ankle_lead left={left:.0%}, right={right:.0%}", flush=True)
                        touchdown_means = [fmean(values) if values else None for values in touchdown_leads]
                        formatted = ["n/a" if value is None else f"{value * 100:.1f} cm" for value in touchdown_means]
                        print(f"[REPLAY] mean_touchdown_lead left={formatted[0]}, right={formatted[1]}", flush=True)
                        if min(left, right) < 0.10 or any(value is None or value < 0.01 for value in touchdown_means):
                            qualification_failures.append(f"{target_vx:.2f} m/s: alternating foot placement")
            print(f"[REPLAY] Completed {steps_run * control_dt:.2f} simulation seconds", flush=True)
            if args.require_foot_placement and qualification_failures:
                print("[REPLAY] Qualification failed: " + ", ".join(qualification_failures), flush=True)
                return 1
            if args.headless and stopped:
                return 1
        finally:
            close_env(raw_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
