"""The Go2 on a flat floor, in Genesis, for PPO.

Adapted from Genesis' examples/locomotion/go2_env.py (v1.4.5, Apache-2.0,
see NOTICE). What differs:
  - joint order and every number come from config.py;
  - commands cover vx, vy and w, and some are "stand still";
  - the leg joints' armature, damping, friction and torque limits are the
    Go2's (unitree_mujoco's model), not Genesis' defaults;
  - domain randomization: floor friction, trunk mass, pushes, sensor noise,
    joint armature / damping / friction, motor gains;
  - an ang_vel_xy penalty, and termination at 25 deg instead of 10;
  - feet: air time, swing clearance and slip rewards (off by default);
  - torsional friction at the contacts, as unitree_mujoco's feet have.
"""
import math

import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat

from go2_train.config import FOOT_OFFSET, LEGS, POLICY_DT, SUBSTEPS


def _rand(lower, upper, shape):
    return (upper - lower) * torch.rand(shape, dtype=gs.tc_float, device=gs.device) + lower


class Go2Env:
    def __init__(self, num_envs, cfgs, show_viewer=False, randomize=True):
        self.num_envs = num_envs
        self.env_cfg = cfgs["env"]
        self.obs_cfg = cfgs["obs"]
        self.reward_cfg = cfgs["reward"]
        self.command_cfg = cfgs["command"]
        self.dr_cfg = cfgs["domain_rand"]
        self.randomize = randomize
        self.num_actions = self.env_cfg["num_actions"]
        self.num_commands = self.command_cfg["num_commands"]
        self.device = gs.device
        self.cfg = self.env_cfg

        self.dt = POLICY_DT
        self.max_episode_length = math.ceil(self.env_cfg["episode_length_s"] / self.dt)
        self.obs_scales = self.obs_cfg["obs_scales"]
        self.reward_scales = dict(self.reward_cfg["reward_scales"])

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=SUBSTEPS),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False,
                max_collision_pairs=20,
                tolerance=1e-5,
                batch_links_info=randomize,      # per-env trunk mass
                batch_dofs_info=randomize,       # per-env joint dynamics and gains
                enable_torsional_friction=True,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, 0.0, 2.5), camera_lookat=(0.0, 0.0, 0.5), camera_fov=40),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf",
                           pos=self.env_cfg["base_init_pos"], quat=self.env_cfg["base_init_quat"]))
        self.scene.build(n_envs=num_envs)

        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(name).dof_start for name in self.env_cfg["joint_names"]],
            dtype=gs.tc_int, device=gs.device)
        self.actions_dof_idx = torch.argsort(self.motors_dof_idx)
        self.robot.set_dofs_kp([self.env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)
        tau = torch.tensor(self.env_cfg["tau_max"], dtype=gs.tc_float, device=gs.device)
        self.robot.set_dofs_force_range(-tau, tau, self.motors_dof_idx)
        a = self.num_actions
        self.robot.set_dofs_armature([self.env_cfg["armature"]] * a, self.motors_dof_idx)
        self.robot.set_dofs_damping([self.env_cfg["joint_damping"]] * a, self.motors_dof_idx)
        self.robot.set_dofs_frictionloss([self.env_cfg["joint_frictionloss"]] * a, self.motors_dof_idx)
        self.robot.set_friction_torsional(self.env_cfg["foot_friction_torsional"])

        self.calf_idx = [self.robot.get_link(f"{leg}_calf").idx_local for leg in LEGS]
        self.foot_offset = torch.tensor(FOOT_OFFSET, dtype=gs.tc_float, device=gs.device)

        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device)
        self.init_base_pos = torch.tensor(self.env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device)
        self.init_base_quat = torch.tensor(self.env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device)
        self.inv_base_init_quat = inv_quat(self.init_base_quat)
        self.init_dof_pos = torch.tensor(   # qpos order, which is the URDF's, not ours
            [self.env_cfg["default_joint_angles"][j.name] for j in self.robot.joints[1:]],
            dtype=gs.tc_float, device=gs.device)
        self.init_qpos = torch.concatenate((self.init_base_pos, self.init_base_quat, self.init_dof_pos))
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][n] for n in self.env_cfg["joint_names"]],
            dtype=gs.tc_float, device=gs.device)

        n, a = num_envs, self.num_actions
        f = dict(dtype=gs.tc_float, device=gs.device)
        self.base_lin_vel = torch.zeros((n, 3), **f)
        self.base_ang_vel = torch.zeros((n, 3), **f)
        self.projected_gravity = torch.zeros((n, 3), **f)
        self.base_pos = torch.zeros((n, 3), **f)
        self.base_quat = torch.zeros((n, 4), **f)
        self.base_euler = torch.zeros((n, 3), **f)
        self.rew_buf = torch.zeros((n,), **f)
        self.reset_buf = torch.ones((n,), dtype=torch.bool, device=gs.device)
        self.episode_length_buf = torch.zeros((n,), dtype=gs.tc_int, device=gs.device)
        self.commands = torch.zeros((n, self.num_commands), **f)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]], **f)
        self.commands_limits = tuple(
            torch.tensor(v, **f) for v in zip(self.command_cfg["lin_vel_x_range"],
                                              self.command_cfg["lin_vel_y_range"],
                                              self.command_cfg["ang_vel_range"]))
        self.actions = torch.zeros((n, a), **f)
        self.last_actions = torch.zeros((n, a), **f)
        self.dof_pos = torch.zeros((n, a), **f)
        self.dof_vel = torch.zeros((n, a), **f)
        self.extras = {}
        self.fixed_command = None
        nf = len(LEGS)
        self.foot_pos = torch.zeros((n, nf, 3), **f)
        self.last_foot_pos = torch.zeros((n, nf, 3), **f)
        self.foot_vel = torch.zeros((n, nf, 3), **f)
        self.contact = torch.zeros((n, nf), dtype=torch.bool, device=gs.device)
        self.last_contact = torch.zeros((n, nf), dtype=torch.bool, device=gs.device)
        self.feet_air_time = torch.zeros((n, nf), **f)

        noise = self.obs_cfg["noise"]
        self.noise_vec = torch.cat([
            torch.full((3,), noise["ang_vel"] * self.obs_scales["ang_vel"]),
            torch.full((3,), noise["gravity"]),
            torch.zeros(3),
            torch.full((a,), noise["dof_pos"] * self.obs_scales["dof_pos"]),
            torch.full((a,), noise["dof_vel"] * self.obs_scales["dof_vel"]),
            torch.zeros(a),
        ]).to(**f)
        self.base_mass = float(self.robot.get_links_mass([0])[0, 0]) if randomize else None
        self.push_steps = max(1, int(self.dr_cfg["push_interval_s"] / self.dt))
        self.torsional_steps = max(1, int(self.dr_cfg.get("torsional_resample_s", 1.0) / self.dt))
        self.steps = 0

        self.reward_functions, self.episode_sums = {}, {}
        for name in self.reward_scales:
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((n,), **f)

        self.reset()

    # ------------------------------------------------------------------ commands

    def _resample_commands(self, envs_idx):
        if self.fixed_command is not None:
            self.commands[:] = self.fixed_command
            return
        cmds = _rand(*self.commands_limits, (self.num_envs, self.num_commands))
        small = torch.linalg.norm(cmds[:, :2], dim=1) < 0.1
        cmds[:, :2] *= (~small)[:, None]
        still = torch.rand(self.num_envs, device=gs.device) < self.command_cfg["zero_prob"]
        cmds *= (~still)[:, None]
        torch.where(envs_idx[:, None], cmds, self.commands, out=self.commands)

    def set_commands(self, commands):
        """For play and export: one fixed command for every env."""
        self.fixed_command = torch.as_tensor(commands, dtype=gs.tc_float, device=gs.device)
        self.commands[:] = self.fixed_command

    # ------------------------------------------------------------------ randomization

    def _randomize(self, envs_mask):
        idx = envs_mask.nonzero().squeeze(-1)
        if idx.numel() == 0:
            return
        k, nl = idx.numel(), self.robot.n_links
        lo, hi = self.dr_cfg["friction_range"]
        self.robot.set_friction_ratio(_rand(lo, hi, (k, 1)).repeat(1, nl), list(range(nl)), idx)
        lo, hi = self.dr_cfg["base_mass_shift"]
        self.robot.set_links_mass(self.base_mass + _rand(lo, hi, (k, 1)), [0], idx)
        a, dofs = self.num_actions, self.motors_dof_idx
        self.robot.set_dofs_armature(_rand(*self.dr_cfg["armature_range"], (k, a)), dofs, idx)
        self.robot.set_dofs_damping(_rand(*self.dr_cfg["joint_damping_range"], (k, a)), dofs, idx)
        self.robot.set_dofs_frictionloss(_rand(*self.dr_cfg["joint_frictionloss_range"], (k, a)), dofs, idx)
        self.robot.set_dofs_kp(self.env_cfg["kp"] * _rand(*self.dr_cfg["kp_scale"], (k, 1)).repeat(1, a), dofs, idx)
        self.robot.set_dofs_kv(self.env_cfg["kd"] * _rand(*self.dr_cfg["kd_scale"], (k, 1)).repeat(1, a), dofs, idx)

    def _push(self):
        mask = (self.episode_length_buf % self.push_steps == 0) & (self.episode_length_buf > 0)
        idx = mask.nonzero().squeeze(-1)
        if idx.numel() == 0:
            return
        v = self.robot.get_dofs_velocity([0, 1])[idx]
        lim = self.dr_cfg["push_vel_xy"]
        self.robot.set_dofs_velocity(v + _rand(-lim, lim, (idx.numel(), 2)), [0, 1], idx)

    # ------------------------------------------------------------------ step

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.env_cfg["simulate_action_latency"] else self.actions
        target = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target[:, self.actions_dof_idx], slice(6, 18))
        self.scene.step()

        self.episode_length_buf += 1
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(self.inv_base_init_quat, self.base_quat), rpy=True, degrees=True)
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)
        self._update_feet()

        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            rew = fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        self._resample_commands(
            self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
        if self.randomize:
            self._push()
            self.steps += 1
            if self.steps % self.torsional_steps == 0:
                lo, hi = self.dr_cfg["foot_friction_torsional_range"]
                self.robot.set_friction_torsional(float(lo + (hi - lo) * torch.rand(1)))

        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        self.reset_buf |= self.scene.rigid_solver.get_error_envs_mask()
        self.extras["time_outs"] = (self.episode_length_buf > self.max_episode_length).to(dtype=gs.tc_float)

        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        self.last_contact.copy_(self.contact)
        self.last_foot_pos.copy_(self.foot_pos)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def _update_feet(self):
        calf_pos = self.robot.get_links_pos(self.calf_idx)
        calf_quat = self.robot.get_links_quat(self.calf_idx)
        self.foot_pos = calf_pos + transform_by_quat(self.foot_offset.expand_as(calf_pos), calf_quat)
        fresh = (self.episode_length_buf <= 1)[:, None, None]       # no velocity across a reset
        self.foot_vel = torch.where(fresh, 0.0, (self.foot_pos - self.last_foot_pos) / self.dt)
        force = self.robot.get_links_net_contact_force()[:, self.calf_idx, 2]
        self.contact = force > self.reward_cfg["contact_force"]

    def _moving(self):
        return (torch.linalg.norm(self.commands[:, :2], dim=1) + torch.abs(self.commands[:, 2])) > 0.1

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def _update_observation(self):
        self.obs_buf = torch.concatenate((
            self.base_ang_vel * self.obs_scales["ang_vel"],
            self.projected_gravity,
            self.commands * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
            self.dof_vel * self.obs_scales["dof_vel"],
            self.actions,
        ), dim=-1)
        if self.randomize:
            self.obs_buf = self.obs_buf + (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_vec

    # ------------------------------------------------------------------ reset

    def _reset_idx(self, envs_idx):
        self.robot.set_qpos(self.init_qpos, envs_idx=envs_idx, zero_velocity=True, skip_forward=True)
        m = envs_idx[:, None]
        torch.where(m, self.init_base_pos, self.base_pos, out=self.base_pos)
        torch.where(m, self.init_base_quat, self.base_quat, out=self.base_quat)
        torch.where(m, self.init_projected_gravity, self.projected_gravity, out=self.projected_gravity)
        torch.where(m, self.default_dof_pos, self.dof_pos, out=self.dof_pos)
        for buf in (self.base_lin_vel, self.base_ang_vel, self.dof_vel, self.actions, self.last_actions):
            buf.masked_fill_(m, 0.0)
        self.episode_length_buf.masked_fill_(envs_idx, 0)
        self.reset_buf.masked_fill_(envs_idx, True)
        self.feet_air_time.masked_fill_(m, 0.0)
        self.contact.masked_fill_(m, True)
        self.last_contact.masked_fill_(m, True)

        n = envs_idx.sum()
        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            mean = torch.where(n > 0, value[envs_idx].sum() / n.clamp(min=1), 0.0)
            self.extras["episode"]["rew_" + key] = mean / self.env_cfg["episode_length_s"]
            value.masked_fill_(envs_idx, 0.0)

        self._resample_commands(envs_idx)
        if self.randomize:
            self._randomize(envs_idx)

    def reset(self):
        self._reset_idx(torch.ones((self.num_envs,), dtype=torch.bool, device=gs.device))
        self._update_observation()
        return self.get_observations()

    # ------------------------------------------------------------------ rewards

    def _reward_tracking_lin_vel(self):
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self):
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    def _reward_feet_air_time(self):
        # legged_gym's: on touchdown, air time beyond the target is rewarded,
        # short hops are penalized.
        contact = self.contact | self.last_contact
        first = (self.feet_air_time > 0) & contact
        self.feet_air_time += self.dt
        rew = torch.sum((self.feet_air_time - self.reward_cfg["feet_air_time_target"]) * first, dim=1)
        self.feet_air_time *= ~contact
        return rew * self._moving()

    def _reward_feet_clearance(self):
        # A foot moving sideways should be up at the target height.
        err = torch.square(self.foot_pos[..., 2] - self.reward_cfg["feet_clearance_target"])
        speed = torch.linalg.norm(self.foot_vel[..., :2], dim=-1)
        return torch.sum(err * torch.sqrt(speed + 1e-6), dim=1) * self._moving()

    def _reward_feet_slip(self):
        speed2 = torch.sum(torch.square(self.foot_vel[..., :2]), dim=-1)
        return torch.sum(speed2 * self.contact, dim=1)
