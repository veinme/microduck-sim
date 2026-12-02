"""Keep a forward command aligned with the line where movement began."""

import torch

from isaaclab.utils.math import quat_apply, wrap_to_pi, yaw_quat
from isaaclab_tasks.contrib.microduck.mdp.commands import MicroDuckVelocityCommand


class StraightLineVelocityCommand(MicroDuckVelocityCommand):
    """Use the policy's yaw-rate input for bounded heading and cross-track correction."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._hold_enabled = False

    def enable_heading_hold(self):
        self._moving = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._origin = torch.zeros((self.num_envs, 2), device=self.device)
        self._heading = torch.zeros(self.num_envs, device=self.device)
        self._forward_axis = torch.zeros((self.num_envs, 3), device=self.device)
        self._forward_axis[:, 0] = 1.0
        self._hold_enabled = True

    def reset(self, env_ids=None):
        if self._hold_enabled:
            self._moving[slice(None) if env_ids is None else env_ids] = False
        return super().reset(env_ids)

    def _update_command(self):
        super()._update_command()
        self.apply_heading_hold()

    def apply_heading_hold(self):
        if not self._hold_enabled:
            return

        position = self.robot.data.root_link_pos_w.torch[:, :2]
        direction = quat_apply(yaw_quat(self.robot.data.root_link_quat_w.torch), self._forward_axis)
        yaw = torch.atan2(direction[:, 1], direction[:, 0])
        moving = self.vel_command_b[:, 0] > 0.01
        starting = moving & ~self._moving
        self._origin = torch.where(starting[:, None], position, self._origin)
        self._heading = torch.where(starting, yaw, self._heading)
        self._moving = moving

        offset = position - self._origin
        left_offset = -offset[:, 0] * torch.sin(self._heading) + offset[:, 1] * torch.cos(self._heading)
        # Look ahead on the original line. Limit the return angle even after larger disturbances.
        return_angle = torch.atan(left_offset / 0.70).clamp(-0.30, 0.30)
        yaw_error = wrap_to_pi(self._heading - return_angle - yaw)
        yaw_rate = (2.6 * yaw_error).clamp(-0.35, 0.35)
        self.vel_command_b[:, 2] = torch.where(moving, yaw_rate, 0.0)
