"""Drive walk, run, stop and turn in Newton with pretrained MicroDuck actors."""

import argparse
import json
import math
from statistics import fmean
from time import monotonic, sleep

from evaluate_forward import (
    MATERIALS, TASK, RslRlVecEnvWrapper, close_env, gym, launch_simulation,
    quat_apply_inverse, resolve_task_config, set_hydra_args, to_dict, torch, yaw_quat,
)
from isaaclab.utils.math import wrap_to_pi
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg
from onnx_policy import OnnxPolicy
from play_continued_microduck import follow_robot


# name, seconds, forward (0=stop, 1=walk, 2=run), turn (+1=left)
DEMO = (
    ("stand", 1.0, 0, 0),
    ("walk", 3.0, 1, 0),
    ("stop_walk", 2.0, 0, 0),
    ("left", 2.5, 0, 1),
    ("right", 2.5, 0, -1),
    ("walk_left", 2.0, 1, 1),
    ("run", 4.0, 2, 0),
    ("stop_run", 2.0, 0, 0),
    ("run_again", 3.0, 2, 0),
    ("right_after_run", 2.5, 0, -1),
    ("stand_final", 1.5, 0, 0),
)


class Locomotion:
    def __init__(self, env):
        self.env = env
        base = env.unwrapped
        self.dt = base.step_dt
        self.robot = base.scene["robot"]
        self.command = base.command_manager.get_command("base_velocity")
        self.walk = OnnxPolicy(MATERIALS / "policies" / "velstand.onnx")
        self.run = OnnxPolicy(MATERIALS / "policies" / "forward_v4.onnx")
        self.observations = env.get_observations()
        self.run_blend = 0.0
        self.run_time = 0.0
        self.turn_recovery_steps = 0
        self.happy_track = None
        self.straight = False
        self.origin, self.reference_yaw = self.pose()

    def enable_happy(self, agent):
        from rsl_rl.models import MLPModel
        from play_microduck_emotion import HappyTrack, pretrained_microduck_checkpoint, read_timeline

        checkpoint = pretrained_microduck_checkpoint()
        if checkpoint is None:
            raise FileNotFoundError("The browser Happy action needs the cached Isaac Lab MicroDuck checkpoint.")
        actor_cfg = to_dict(agent.actor)
        if actor_cfg.pop("class_name") != "MLPModel":
            raise ValueError("Expected an MLP actor for the pretrained MicroDuck checkpoint.")
        self.happy_actor = MLPModel(self.observations, agent.obs_groups, "actor", 14, **actor_cfg).to(self.env.device)
        weights = torch.load(checkpoint, map_location=self.env.device, weights_only=True)
        self.happy_actor.load_state_dict(weights["actor_state_dict"], strict=True)
        self.happy_actor.eval()
        timeline = read_timeline(MATERIALS / "emotions" / "happy.json")
        self.happy_track = HappyTrack(timeline, self.dt, self.env.device)

    def pose(self):
        position = self.robot.data.root_link_pos_w.torch[:, :2].clone()
        heading = yaw_quat(self.robot.data.root_link_quat_w.torch)
        yaw = wrap_to_pi(2.0 * torch.atan2(heading[:, 2], heading[:, 3]))
        return position, yaw

    def at_rest(self):
        data = self.robot.data
        speed_sq = data.root_link_lin_vel_w.torch[0, :2].square().sum()
        yaw_rate = data.root_link_ang_vel_w.torch[0, 2].abs()
        upright = data.projected_gravity_b.torch[0, 2] < -0.98
        return ((speed_sq < 0.10**2) & (yaw_rate < 0.60) & upright).item()

    def step(self, forward, turn, happy_step=None):
        if turn:
            self.turn_recovery_steps = round(0.64 / self.dt)
        elif self.turn_recovery_steps:
            self.turn_recovery_steps -= 1
            if forward == 2:
                forward = 0
        wants_run = forward == 2 and turn == 0
        self.run_time = self.run_time + self.dt if wants_run else 0.0
        blend_step = self.dt / (0.20 if wants_run else 0.16)
        self.run_blend = min(1.0, self.run_blend + blend_step) if wants_run else max(0.0, self.run_blend - blend_step)
        position, yaw = self.pose()
        straight = forward > 0 and turn == 0
        if straight and not self.straight:
            self.origin, self.reference_yaw = position, yaw
        self.straight = straight
        delta = position - self.origin
        lateral = -delta[:, 0] * self.reference_yaw.sin() + delta[:, 1] * self.reference_yaw.cos()
        yaw_error = wrap_to_pi(self.reference_yaw - torch.atan(lateral / 0.70).clamp(-0.30, 0.30) - yaw)
        heading_correction = 2.6 * yaw_error

        # Both feedforward actors receive the same live state and previous executed action.
        # During the handoff they receive different velocity goals.
        obs_command = self.observations["policy"][:, 48:51]
        if self.run_blend < 1.0:
            self.command[:, 0] = 0.58 if forward else 0.0
            turn_rate = 0.45 if forward else 0.86
            self.command[:, 2] = (
                heading_correction.clamp(-0.55, 0.55) if straight else turn_rate * turn * (1 - self.run_blend)
            )
            obs_command.copy_(self.command)
            action = self.walk(self.observations)
        if self.run_blend > 0.0:
            run_target = 0.32 + 0.36 * min(1.0, self.run_time / 0.70)
            self.command[:, 0] = run_target if wants_run else (0.58 if forward else 0.0)
            self.command[:, 2] = heading_correction.clamp(-0.35, 0.35) if straight else 0.0
            obs_command.copy_(self.command)
            run_action = self.run(self.observations)
            if self.run_blend < 1.0:
                action.lerp_(run_action, self.run_blend)
            else:
                action = run_action
        if happy_step is not None:
            # The standing action above is the neutral endpoint of the handoff.
            self.observations["policy"][:, 51:55] = self.happy_track.head[happy_step]
            expression = self.happy_track.apply(self.happy_actor(self.observations), happy_step)
            fade_steps = max(1, round(0.24 / self.dt))
            weight = min(1.0, happy_step / fade_steps, (self.happy_track.steps - 1 - happy_step) / fade_steps)
            action.lerp_(expression, weight)
        self.observations, _, done, _ = self.env.step(action)
        return done.bool()


def wait_for_control_tick(deadline, dt):
    # Preserve the control schedule through small delays and drop backlog after a long stall.
    now = monotonic()
    deadline += dt
    if deadline < now - dt:
        deadline = now
    sleep(max(0.0, deadline - now))
    return deadline


def run_keyboard(driver, viewer, browser=False):
    if not browser:
        viewer.set_camera_keys_enabled(False)
    print("[LOCOMOTION] Focus the viewer. Hold W to move. Use 2 for run or 1 for walk. "
          "A/D turn. Release movement keys or hold S to stop.", flush=True)
    if browser:
        print("[LOCOMOTION] Press H for Happy.", flush=True)
    gear = 1
    previous = None
    happy_step = None
    braking_steps = still_steps = 0
    deadline = monotonic()
    while browser or viewer.is_running():
        if viewer.is_key_down("1"):
            gear = 1
        elif viewer.is_key_down("2"):
            gear = 2
        turn = int(viewer.is_key_down("a")) - int(viewer.is_key_down("d"))
        forward = gear if viewer.is_key_down("w") else 0
        if viewer.is_key_down("s"):
            forward = turn = 0
        if browser:
            vision_turn = viewer.vision_turn()
            if vision_turn is not None:
                forward, turn = 0, vision_turn
        if browser and viewer.consume_happy_request() and happy_step is None:
            happy_step = -1
            braking_steps = still_steps = 0
            print("[LOCOMOTION] Happy requested", flush=True)
        expression_step = None
        phase = 0
        if happy_step is not None:
            forward = turn = 0
            phase = 1 if happy_step < 0 else 2
            expression_step = happy_step if phase == 2 else None
        if (forward, turn) != previous:
            print(f"[LOCOMOTION] gear={gear}, forward={forward}, turn={turn}", flush=True)
            previous = (forward, turn)
        if not browser:
            follow_robot(viewer, driver.robot)
        done = driver.step(forward, turn, happy_step=expression_step)[0].item()
        if browser:
            viewer.publish(done, phase=phase)
        if done:
            driver.run_blend = 0.0
            driver.run_time = 0.0
            driver.turn_recovery_steps = 0
            driver.straight = False
            happy_step = None
            print("[LOCOMOTION] Episode reset", flush=True)
        elif phase == 1:
            braking_steps += 1
            still_steps = still_steps + 1 if driver.at_rest() else 0
            if braking_steps * driver.dt >= 0.60 and still_steps * driver.dt >= 0.24:
                happy_step = 0
            elif braking_steps * driver.dt >= 2.5:
                happy_step = None
                print("[LOCOMOTION] Happy cancelled before the robot settled", flush=True)
        elif phase == 2:
            happy_step += 1
            if happy_step >= driver.happy_track.steps:
                happy_step = None
                print("[LOCOMOTION] Happy completed", flush=True)
        deadline = wait_for_control_tick(deadline, driver.dt)


def run_demo(driver, viewer, publish=None):
    base = driver.env.unwrapped
    sensor = base.scene.sensors["contact_forces"]
    feet, _ = sensor.find_sensors(["ankle_left", "ankle_right"], preserve_order=True)
    results = []
    started = deadline = monotonic()
    for name, duration, speed, turn in DEMO:
        start_pos, start_yaw = driver.pose()
        samples = []
        print(f"[LOCOMOTION] {name}", flush=True)
        for _ in range(round(duration / driver.dt)):
            if viewer is not None and not viewer.is_running():
                return None
            if viewer is not None:
                follow_robot(viewer, driver.robot)
            done = driver.step(speed, turn)
            if publish is not None:
                publish(done[0].item())
            robot = driver.robot
            heading = yaw_quat(robot.data.root_link_quat_w.torch)
            velocity = quat_apply_inverse(heading, robot.data.root_link_lin_vel_w.torch)
            yaw_rate = robot.data.root_link_ang_vel_w.torch[:, 2]
            loads = sensor.data.net_forces_w.torch[:, feet].norm(dim=-1)
            samples.append(torch.column_stack((velocity[:, :2], yaw_rate, loads, done)))
            if viewer is not None or publish is not None:
                deadline = wait_for_control_tick(deadline, driver.dt)
        series = torch.stack(samples)
        window = series[-round(1.0 / driver.dt):]
        end_pos, end_yaw = driver.pose()
        offset = end_pos - start_pos
        lateral = -offset[:, 0] * start_yaw.sin() + offset[:, 1] * start_yaw.cos()
        forward = offset[:, 0] * start_yaw.cos() + offset[:, 1] * start_yaw.sin()
        metrics = torch.column_stack((
            window[:, :, 0].mean(dim=0), window[:, :, :2].norm(dim=-1).mean(dim=0),
            window[:, :, 2].mean(dim=0), forward, lateral, wrap_to_pi(end_yaw - start_yaw),
            (window[:, :, 3:5] < 0.25).all(dim=-1).float().mean(dim=0), series[:, :, 5].any(dim=0),
        )).cpu().tolist()
        results.append((name, metrics))
    if viewer is not None or publish is not None:
        ticks = sum(round(duration / driver.dt) for _, duration, _, _ in DEMO)
        simulated = ticks * driver.dt
        elapsed = monotonic() - started
        print(f"[LOCOMOTION] {simulated:.2f} s simulated in {elapsed:.2f} s "
              f"({simulated / elapsed:.2f}x real time, {ticks / elapsed:.1f} control steps/s)", flush=True)
    return results


def run_scene(args, seed, count):
    visible = not (args.check or args.browser)
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
    cfg.scene.num_envs = count
    cfg.seed = seed
    cfg.sim.device = "cuda:0"
    if args.control_ms == 4:
        # Newton advances one complete physics step per command in this experiment.
        cfg.sim.dt = 0.004
        cfg.decimation = 1
        cfg.sim.render_interval = cfg.decimation
        cfg.scene.contact_forces.update_period = cfg.sim.dt
        cfg.scene.self_collision.update_period = cfg.sim.dt
    cfg.curriculum = None
    # The two saved actors consume only policy observations. Playback never uses rewards.
    cfg.observations.critic = None
    cfg.rewards = {}
    cfg.episode_length_s = 600.0
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_standing_envs = cmd.rel_forward_envs = cmd.rel_turn_in_place_envs = 0.0
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (601.0, 601.0)
    cmd.debug_vis = False
    cfg.commands.head_pose.ranges = ((0.0, 0.0),) * 4
    cfg.commands.body_pose.ranges = ((0.0, 0.0),) * 6
    cfg.sim.visualizer_cfgs = [VisualizerCfg(
        backend=NewtonGLBackendCfg(enable_shadows=False, enable_sky=False),
        window=WindowCfg(size=(800, 450), fps=60.0),
        focal_length=28.0,
        enable_live_plots=False,
        enable_markers=False,
    )] if visible else []
    torch.manual_seed(seed)
    with launch_simulation(cfg):
        raw_env = gym.make(TASK, cfg=cfg)
        try:
            env = RslRlVecEnvWrapper(raw_env, clip_actions=agent.clip_actions)
            driver = Locomotion(env)
            print(f"[LOCOMOTION] physics={env.unwrapped.physics_dt * 1000:g} ms, "
                  f"control={driver.dt * 1000:g} ms", flush=True)
            viewer = env.unwrapped.sim.visualizers[0] if visible else None
            with torch.inference_mode():
                if args.browser:
                    from microduck_browser import BrowserViewer

                    if not args.demo:
                        driver.enable_happy(agent)
                    with BrowserViewer(driver, demo=args.demo) as browser:
                        browser.wait_for_client()
                        if args.demo:
                            return run_demo(driver, None, publish=browser.publish)
                        return run_keyboard(driver, browser, browser=True)
                if args.demo or args.check:
                    return run_demo(driver, viewer)
                run_keyboard(driver, viewer)
        finally:
            close_env(raw_env)


def summarize(results):
    fields = ("vx_m_s", "speed_m_s", "yaw_rad_s", "forward_m", "lateral_m", "heading_change_rad",
              "both_feet_low_force_fraction", "ended_early")
    summary = {}
    for name, rows in results.items():
        summary[name] = {
            field: {"mean": fmean(values), "min": min(values), "max": max(values)}
            for field, values in zip(fields, zip(*rows, strict=True), strict=True)
        }
        summary[name]["early_ends"] = sum(row[-1] for row in rows)
        print(f"[CHECK] {name:16s} vx={fmean(x[0] for x in rows):+.3f} "
              f"speed={fmean(x[1] for x in rows):.3f} yaw={fmean(x[2] for x in rows):+.3f} "
              f"travel={fmean(x[3] for x in rows):+.2f}/{fmean(abs(x[4]) for x in rows):.2f} m "
              f"low_foot_load={fmean(x[6] for x in rows):.1%} "
              f"early_ends={int(summary[name]['early_ends'])}/{len(rows)}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Replay the motion sequence with the viewer")
    mode.add_argument("--check", action="store_true", help="Run the motion sequence headless and write a report")
    parser.add_argument("--browser", action="store_true", help="Draw in a local web viewer with independent refresh")
    parser.add_argument("--control-ms", type=int, choices=(20, 4), default=20,
                        help="Control period in simulated milliseconds. 4 ms is an experimental mode.")
    args = parser.parse_args()
    if args.check and args.browser:
        parser.error("--check is headless and cannot be used with --browser")
    set_hydra_args([])
    if not args.check:
        try:
            result = run_scene(args, 42, 1)
            if result is not None:
                summarize(dict(result))
        except KeyboardInterrupt:
            pass
        return 0
    seeds = (42, 43, 44)
    envs = 8
    all_rows = {name: [] for name, *_ in DEMO}
    for seed in seeds:
        for name, rows in run_scene(args, seed, envs):
            all_rows[name].extend(rows)
    summary = summarize(all_rows)
    passed = (
        all(phase["early_ends"] == 0 for phase in summary.values())
        and summary["walk"]["vx_m_s"]["min"] > 0.18
        and min(summary[name]["vx_m_s"]["min"] for name in ("run", "run_again")) > 0.54
        and summary["left"]["yaw_rad_s"]["min"] > 0.20
        and max(summary[name]["yaw_rad_s"]["max"] for name in ("right", "right_after_run")) < -0.20
        and max(summary[name]["speed_m_s"]["max"] for name in ("stop_walk", "stop_run", "stand_final")) < 0.05
    )
    filename = "locomotion-current-4ms.json" if args.control_ms == 4 else "locomotion-current.json"
    report = MATERIALS / "reports" / filename
    report.write_text(json.dumps({
        "control_period_ms": args.control_ms,
        "seeds": seeds, "envs_per_seed": envs, "sequence": DEMO, "passed": passed, "phases": summary,
        "policies": json.loads((MATERIALS / "policies" / "locomotion.json").read_text(encoding="utf-8-sig")),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[CHECK] {'PASS' if passed else 'FAIL'} | {report}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
