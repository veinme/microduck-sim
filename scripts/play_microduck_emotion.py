"""Replay a MicroDuck expression from head targets and a mirrored hop timeline."""

import argparse
from bisect import bisect_right
from itertools import groupby
import json
import math
from pathlib import Path
from time import monotonic, sleep

from evaluate_forward import (
    MATERIALS, TASK, OnPolicyRunner, RslRlVecEnvWrapper, close_env, gym,
    launch_simulation, resolve_task_config, set_hydra_args, to_dict, torch,
)
from scipy.spatial import ConvexHull
from newton import ShapeFlags
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_CFG, MICRODUCK_JOINT_NAMES
from isaaclab_tasks.contrib.microduck.mdp.commands import UniformPoseDeltaCommand
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg


class TimelineHeadCommand(UniformPoseDeltaCommand):
    frames = None

    def _update_command(self):
        if self.frames is not None:
            step = self._env.episode_length_buf.clamp(max=len(self.frames) - 1)
            self.command.copy_(self.frames[step])


def interpolate(track, step_times, device):
    """The first entry of each frame is elapsed seconds, the rest are targets."""
    frame_times = [frame[0] for frame in track]
    samples = []
    for time in step_times:
        right = min(max(bisect_right(frame_times, time), 1), len(track) - 1)
        start, end = track[right - 1], track[right]
        fraction = min(1.0, max(0.0, (time - start[0]) / (end[0] - start[0])))
        samples.append([a + (b - a) * fraction for a, b in zip(start[1:], end[1:], strict=True)])
    return torch.tensor(samples, device=device)


def pretrained_microduck_checkpoint():
    name = "IsaacContrib-Velocity-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt"
    return next(Path(".pretrained_checkpoints/rsl_rl").rglob(name), None)


def read_timeline(path):
    timeline = json.loads(path.read_text(encoding="utf-8"))
    head, hop = timeline["head_keyframes"], timeline["hop_keyframes"]
    motion = timeline.get("motion", "hop")
    if motion not in ("grounded", "hop"):
        raise ValueError("motion must be 'grounded' or 'hop'.")
    reference = timeline.get("hop_reference", "default")
    if reference not in ("default", "stance"):
        raise ValueError("hop_reference must be 'default' or 'stance'.")
    for track in (head, hop):
        if (len(track) < 2 or any(len(frame) != 5 or not all(map(math.isfinite, frame)) for frame in track)
                or any(a[0] >= b[0] for a, b in zip(track, track[1:]))):
            raise ValueError("Each track needs finite values and strictly increasing frame times.")
    if head[0] != [0.0] * 5 or hop[0][0] < 0.2 or any(not 0.0 <= row[-1] <= 1.0 for row in hop):
        raise ValueError("The head starts at neutral, and hop weights must be between 0 and 1.")
    if hop[0][-1] != 0.0 or hop[-1][-1] != 0.0 or not hop[-1][0] < head[-1][0] <= 20.0:
        raise ValueError("The hop starts and ends at zero weight and finishes before the head track.")
    return timeline


class HappyTrack:
    """Sample the same head targets and mirrored leg offsets in both viewers."""

    def __init__(self, timeline, dt, device):
        head, hop = timeline["head_keyframes"], timeline["hop_keyframes"]
        self.steps = round(head[-1][0] / dt)
        times = [step * dt for step in range(self.steps + 1)]
        self.head = interpolate(head, times, device)
        hop_frames = interpolate(hop, times, device)
        self.leg_offsets = torch.cat((hop_frames[:, :3], -hop_frames[:, :3]), dim=-1)
        self.weights = hop_frames[:, 3]
        self.leg_joints = [MICRODUCK_JOINT_NAMES.index(f"{side}_{joint}")
                           for side in ("left", "right") for joint in ("hip_pitch", "knee", "ankle")]
        self.hop_start = math.ceil(hop[0][0] / dt)
        self.reference = timeline.get("hop_reference", "default")
        self.stance = torch.zeros_like(self.leg_offsets[0])

    def apply(self, action, step):
        if step < self.hop_start:
            if self.reference == "stance":
                self.stance.copy_(action[0, self.leg_joints])
        else:
            action[:, self.leg_joints] = torch.lerp(
                action[:, self.leg_joints], self.stance + self.leg_offsets[step], self.weights[step],
            )
        return action


def body_mesh_points(model, body_names, device):
    """Pack the outermost rendered vertices of each link in its local frame."""
    flags = model.shape_flags.numpy()
    transforms = model.shape_transform.numpy()
    scales = model.shape_scale.numpy()
    parents = model.shape_body.numpy()
    pieces = {name: [] for name in body_names}
    for index, parent in enumerate(parents):
        if parent < 0 or not flags[index] & int(ShapeFlags.VISIBLE):
            continue
        path = model.body_label[parent]
        if "/env_0/" not in path:
            continue
        mesh = model.shape_source[index]
        vertices = torch.as_tensor(mesh.vertices * scales[index])
        frame = torch.as_tensor(transforms[index])
        pieces[path.rsplit("/", 1)[-1]].append(quat_apply(frame[3:], vertices) + frame[:3])

    names, outlines = [], []
    for name, link_pieces in pieces.items():
        if link_pieces:
            points = torch.cat(link_pieces)
            names.append(name)
            outlines.append(points[ConvexHull(points.numpy()).vertices])
    width = max(map(len, outlines))
    packed = torch.stack([torch.cat((points, points[:1].expand(width - len(points), -1))) for points in outlines])
    return names, packed.to(device)


def report_motion(history, physics_dt, start, end, motion):
    # Columns are foot loads, shoe clearances, trunk xy, whole-body clearance, trunk z and tilt.
    worst_time = min(range(len(history)), key=lambda i: history[i][6])
    minimum = history[worst_time][6]
    print(f"[EMOTION] min_mesh_clearance={minimum * 1000:+.2f} mm "
          f"at {(worst_time + 1) * physics_dt:.3f} s", flush=True)
    before_jump = history[round(start / physics_dt) - 1]
    active = history[round(start / physics_dt) - 1:]
    drift = max(math.hypot(row[4] - before_jump[4], row[5] - before_jump[5]) for row in active)
    tilt = max(row[8] for row in active)
    print(f"[EMOTION] max_horizontal_drift={drift * 100:.1f} cm, max_trunk_tilt={math.degrees(tilt):.1f} deg",
          flush=True)
    airborne = []
    for index, row in enumerate(history, 1):
        time = index * physics_dt
        airborne.append(start < time < end and max(row[:2]) < 0.25 and row[6] > 0.006)
    flights = []
    for is_airborne, samples in groupby(enumerate(airborne, 1), key=lambda pair: pair[1]):
        if is_airborne:
            window = [index for index, _ in samples]
            if len(window) * physics_dt >= 0.030:
                flights.append(window)
    both_down = all(min(row[:2]) >= 0.3 for row in history[-round(0.06 / physics_dt):])
    if motion == "grounded":
        pose_rows = history[round(start / physics_dt) - 1:round(end / physics_dt)]
        height_range = max(row[7] for row in pose_rows) - min(row[7] for row in pose_rows)
        support = sum(sum(row[:2]) >= 0.3 for row in pose_rows) / len(pose_rows)
        print(f"[EMOTION] grounded bounce, trunk_height_range={height_range * 100:.1f} cm, "
              f"support={support:.1%}, confirmed_flights={len(flights)}, final_both_feet_down={both_down}", flush=True)
        return minimum >= -0.002 and not flights and both_down and support >= 0.9 and drift <= 0.04 and tilt <= math.radians(15)
    if not flights:
        print("[EMOTION] No full-body flight with at least 6 mm of clearance for 30 ms.", flush=True)
        return False
    indices = max(flights, key=len)
    peak_index = max(indices, key=lambda index: history[index - 1][6])
    left_clearance, right_clearance = history[peak_index - 1][2:4]
    crouch_z = min(row[7] for row in history[round(start / physics_dt) - 1:indices[0]])
    rise = max(history[index - 1][7] for index in indices) - crouch_z
    print(f"[EMOTION] hops={len(flights)}, flight={len(indices) * physics_dt * 1000:.0f} ms "
          f"at {indices[0] * physics_dt:.3f} s, "
          f"peak_at={peak_index * physics_dt:.3f} s, "
          f"shoe_clearance_left/right={left_clearance * 1000:.1f}/{right_clearance * 1000:.1f} mm, "
          f"whole_body_clearance={history[peak_index - 1][6] * 1000:.1f} mm, "
          f"trunk_rise_from_crouch={rise * 100:.1f} cm, final_both_feet_down={both_down}", flush=True)
    return minimum >= -0.002 and len(flights) == 1 and both_down and drift <= 0.10 and tilt <= math.radians(25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--timeline", type=Path, default=MATERIALS / "emotions" / "happy.json")
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true")
    mode.add_argument("--record", action="store_true", help="Save an MP4 to reports/replays")
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = pretrained_microduck_checkpoint()
        if args.checkpoint is None:
            parser.error("Could not find the pretrained MicroDuck checkpoint cached by Isaac Lab. Use --checkpoint.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    try:
        timeline = read_timeline(args.timeline)
        head, hop = timeline["head_keyframes"], timeline["hop_keyframes"]
        motion = timeline.get("motion", "hop")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Invalid timeline {args.timeline}: {exc}")

    set_hydra_args([])
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
    cfg.scene.num_envs = 1
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = "cuda:0"
    cfg.curriculum = None
    cfg.scene.robot.spawn.usd_path = MICRODUCK_ALLCOLLISIONS_CFG.spawn.usd_path
    cfg.scene.robot.spawn.articulation_props.self_collision_enabled = False
    # Start resolving contacts slightly earlier to limit visible sole penetration on landing.
    cfg.sim.physics.default_shape_cfg.margin = 0.002
    cfg.sim.physics.default_shape_cfg.ke = 5000.0
    # Replay the authored hop from the same stance and actuator settings each time.
    cfg.observations.policy.imu.params.update(max_angle_deg=0.0, min_lag=0, max_lag=0)
    cfg.events.reset_base.params["pose_range"] = {}
    for event in ("foot_friction", "encoder_bias", "mass_inertia", "randomize_com",
                  "randomize_head_com", "randomize_joint_friction", "randomize_armature"):
        setattr(cfg.events, event, None)
    servos = cfg.scene.robot.actuators["servos"]
    servos.vin_range = (servos.vin, servos.vin)
    servos.vin_drop_gain_range = (0.0, 0.0)
    servos.min_delay = servos.max_delay = 4
    velocity = cfg.commands.base_velocity
    velocity.heading_command = False
    velocity.rel_standing_envs = 1.0
    velocity.rel_forward_envs = velocity.rel_turn_in_place_envs = 0.0
    velocity.ranges.lin_vel_x = velocity.ranges.lin_vel_y = velocity.ranges.ang_vel_z = (0.0, 0.0)
    velocity.debug_vis = False
    cfg.commands.head_pose.class_type = TimelineHeadCommand
    cfg.commands.head_pose.ranges = ((0.0, 0.0),) * 4
    cfg.commands.body_pose.ranges = ((0.0, 0.0),) * 6
    cfg.episode_length_s = head[-1][0] + 2.0
    cfg.sim.visualizer_cfgs = [] if args.headless else [VisualizerCfg(
        backend=NewtonGLBackendCfg(), window=WindowCfg(size=(960, 544)),
        eye=(0.48, 0.60, 0.30), lookat=(0.0, 0.0, 0.15), focal_length=31.0,
    )]
    control_dt = cfg.sim.dt * cfg.decimation
    steps = round(head[-1][0] / control_dt)
    if args.record:
        cfg.video_recorders = [VideoRecorderCfg(
            source="viz:newton_gl", output_dir=str(MATERIALS / "reports" / "replays"),
            video_length=steps, frame_stride=1, fps=round((1.0 if motion == "grounded" else 0.5) / control_dt),
            output_filename_prefix=f"{args.timeline.stem}_{motion}_seed_{args.seed}",
        )]

    torch.manual_seed(args.seed)
    with launch_simulation(cfg):
        raw = gym.make(TASK, cfg=cfg)
        original_scene_update = raw.unwrapped.scene.update
        try:
            env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
            base = env.unwrapped
            runner = OnPolicyRunner(env, to_dict(agent), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint), map_location=agent.device)
            policy = runner.get_inference_policy(device=agent.device)
            robot = base.scene["robot"]
            feet = ["ankle_left", "ankle_right"]
            mesh_links, mesh_points = body_mesh_points(
                base.sim.backend_manager.backend.model, robot.body_names, env.device,
            )
            mesh_bodies, _ = robot.find_bodies(mesh_links, preserve_order=True)
            foot_mesh_ids = [mesh_links.index(foot) for foot in feet]
            up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
            floor_z = base.scene.env_origins[0, 2]
            contact = base.scene.sensors["contact_forces"]
            foot_sensors, _ = contact.find_sensors(feet, preserve_order=True)
            viewer = base.sim.visualizers[0] if base.sim.visualizers else None
            track = HappyTrack(timeline, control_dt, env.device)
            base.command_manager.get_term("head_pose").frames = track.head

            # Measure ground contact at 5 ms while preserving the 20 ms policy update.
            base._handle_physics_actions()
            if base._physics_handles_decimation:
                base.sim.backend_manager.set_decimation(1)
                base._physics_handles_decimation = False
            history = []

            def sample_after_update(dt):
                original_scene_update(dt)
                if math.isclose(dt, base.physics_dt):
                    forces = contact.data.net_forces_w.torch[0, foot_sensors].norm(dim=-1)
                    poses = robot.data.body_link_pose_w.torch[0, mesh_bodies]
                    local_up = quat_apply_inverse(poses[:, 3:], up)
                    clearance = torch.einsum("bc,bkc->bk", local_up, mesh_points).amin(dim=-1)
                    clearance += poses[:, 2] - floor_z
                    trunk = robot.data.root_link_pos_w.torch[0]
                    tilt = torch.acos((-robot.data.projected_gravity_b.torch[0, 2]).clamp(-1.0, 1.0))
                    history.append(torch.cat((forces, clearance[foot_mesh_ids], trunk[:2],
                                              clearance.amin().view(1), trunk[2:], tilt.view(1))))

            base.scene.update = sample_after_update
            observations = env.get_observations()
            print(f"[EMOTION] {args.timeline.stem}, {steps * control_dt:.2f} s, "
                  f"{args.checkpoint.stem}, seed={args.seed}", flush=True)
            with torch.inference_mode():
                for step in range(steps):
                    started = monotonic()
                    if viewer is not None:
                        if not viewer.is_running():
                            return 0
                        x, y = robot.data.root_link_pos_w.torch[0, :2].tolist()
                        viewer.set_camera_view((x + 0.48, y + 0.60, 0.30), (x, y, 0.15))
                    action = track.apply(policy(observations), step)
                    observations, _, done, _ = env.step(action)
                    if done[0].item():
                        print(f"[EMOTION] Episode ended at {(step + 1) * control_dt:.2f} s.", flush=True)
                        return 1
                    if viewer is not None and not args.record:
                        sleep(max(0.0, control_dt - (monotonic() - started)))

            if len(history) != steps * cfg.decimation:
                raise RuntimeError("The contact trace did not capture every physics step.")
            return 0 if report_motion(
                torch.stack(history).tolist(), base.physics_dt, hop[0][0], hop[-1][0] + 0.55, motion,
            ) else 1
        except KeyboardInterrupt:
            return 0
        finally:
            raw.unwrapped.scene.update = original_scene_update
            close_env(raw)


if __name__ == "__main__":
    raise SystemExit(main())
