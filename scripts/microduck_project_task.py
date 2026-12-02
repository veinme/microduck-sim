"""MicroDuck project task with forward foot-placement feedback."""

import gymnasium as gym
import torch

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab_tasks.contrib.microduck.flat_env_cfg import MicroDuckVelocityFlatEnvCfg, RewardsCfg


def forward_foot_placement(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """Give both feet feedback for reaching forward late in swing and at touchdown."""
    robot = env.scene[asset_cfg.name]
    ankles = robot.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    heading = yaw_quat(robot.data.root_link_quat_w.torch)
    left_lead = quat_apply_inverse(heading, ankles[:, 0] - ankles[:, 1])[:, 0]
    lead = torch.stack((left_lead, -left_lead), dim=1).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    target_vx = env.command_manager.get_command("base_velocity")[:, 0]
    desired_lead = (0.16 * target_vx).clamp(0.045, 0.09)
    placement = (0.5 + 0.5 * lead / desired_lead[:, None]).clamp(0.0, 1.0)

    sensor = env.scene.sensors[sensor_cfg.name]
    current_air = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    last_air = sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    late_swing = ((current_air - 0.06) / 0.12).clamp(0.0, 1.0)
    late_swing = late_swing * ((current_air <= 0.26) & contact.flip(dims=(1,)))
    touchdown = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids].bool()
    touchdown = touchdown & (last_air >= 0.08) & (last_air <= 0.34)
    score = (placement * (late_swing + 5.0 * touchdown)).sum(dim=1)
    return score * (target_vx >= 0.25)


@configclass
class FootPlacementRewardsCfg(RewardsCfg):
    forward_foot_placement = RewardTermCfg(
        func=forward_foot_placement,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["ankle_left", "ankle_right"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["ankle_left", "ankle_right"], preserve_order=True),
        },
    )


@configclass
class MicroDuckFootPlacementEnvCfg(MicroDuckVelocityFlatEnvCfg):
    rewards: FootPlacementRewardsCfg = FootPlacementRewardsCfg()


def register_task():
    gym.register(
        id="IsaacContrib-Velocity-Flat-MicroDuck-FootPlacement",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": MicroDuckFootPlacementEnvCfg,
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg:MicroDuckPPORunnerCfg"
            ),
        },
    )
