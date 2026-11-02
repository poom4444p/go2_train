"""Everything a training run is set by, in one place.

The env, the exported spec and the board read the same numbers. Joint order
is go2_board's (FR, FL, RR, RL x hip, thigh, calf), so the policy's 12 inputs
and outputs need no remapping on the board.
"""
import copy

LEGS = ("FR", "FL", "RR", "RL")
PARTS = ("hip", "thigh", "calf")
JOINT_NAMES = [f"{leg}_{part}_joint" for leg in LEGS for part in PARTS]

# The pose the policy acts around (rad). Genesis' Go2 example's: thighs
# further forward behind, a deeper crouch than go2_board's STAND.
DEFAULT_JOINT_ANGLES = {
    "FR_hip_joint": 0.0, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
    "FL_hip_joint": 0.0, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
    "RR_hip_joint": 0.0, "RR_thigh_joint": 1.0, "RR_calf_joint": -1.5,
    "RL_hip_joint": 0.0, "RL_thigh_joint": 1.0, "RL_calf_joint": -1.5,
}

POLICY_DT = 0.02      # 50 Hz; the board runs the policy every 10th 2 ms tick
SUBSTEPS = 2          # physics at 10 ms

ENV = {
    "num_actions": 12,
    "joint_names": JOINT_NAMES,
    "default_joint_angles": DEFAULT_JOINT_ANGLES,
    "kp": 20.0,
    "kd": 0.5,
    "termination_if_roll_greater_than": 25,    # deg; the example's 10 ends every push
    "termination_if_pitch_greater_than": 25,
    "base_init_pos": [0.0, 0.0, 0.42],
    "base_init_quat": [1.0, 0.0, 0.0, 0.0],
    "episode_length_s": 20.0,
    "resampling_time_s": 4.0,
    "action_scale": 0.25,
    "simulate_action_latency": True,           # sim applies the previous action
    "clip_actions": 100.0,
    # The leg joints' dynamics, nominal. Genesis' own defaults (armature 0.1,
    # no damping or friction, calf limit 35.55 N*m) are not the Go2's: a policy
    # trained on them spins in unitree_mujoco, whose Go2 model these copy.
    "tau_max": [23.7, 23.7, 45.43] * 4,       # go2_board's TAU_MAX
    "armature": 0.01,
    "joint_damping": 0.1,
    "joint_frictionloss": 0.2,
    # The feet resist spinning on the floor (unitree_mujoco's foot: condim 6,
    # torsional 0.02). Without it the policy learns to turn on frictionless
    # pivots and turns at 70 % of its command there.
    "foot_friction_torsional": 0.02,
}

OBS = {
    "obs_scales": {"lin_vel": 2.0, "ang_vel": 0.25, "dof_pos": 1.0, "dof_vel": 0.05},
    # Uniform noise, in the measured quantity's own units, before scaling.
    "noise": {"ang_vel": 0.2, "gravity": 0.05, "dof_pos": 0.01, "dof_vel": 1.5},
}

# The observation, in order. The board builds exactly this vector.
OBS_LAYOUT = [
    ("base_ang_vel", 3),         # rad/s, trunk frame (IMU gyro)
    ("projected_gravity", 3),    # unit gravity in the trunk frame (from the IMU quaternion)
    ("commands", 3),             # vx, vy (m/s), w (rad/s) from the brain
    ("dof_pos_minus_default", 12),
    ("dof_vel", 12),
    ("last_action", 12),         # the policy's previous output, clipped, unscaled
]
OBS_SIZE = sum(n for _, n in OBS_LAYOUT)

FOOT_OFFSET = [0.0, 0.0, -0.213]   # the foot's centre in its calf link's frame (go2.xml, the URDF)
FOOT_RADIUS = 0.022

REWARD = {
    "tracking_sigma": 0.25,
    "base_height_target": 0.3,
    "feet_air_time_target": 0.5,      # s; legged_gym's
    "feet_clearance_target": 0.08,    # m of the foot's centre above the floor in swing
    "contact_force": 1.0,             # N on the calf link that counts as touching
    "reward_scales": {
        # go2_flat_v3 had feet_air_time 1.0, feet_clearance -1.0, feet_slip -0.1:
        # it tracked a little worse than v2 in unitree_mujoco, so they are off.
        # The functions stay in env.py; add a scale here to turn one on.
        "tracking_lin_vel": 1.0,
        "tracking_ang_vel": 0.5,
        "lin_vel_z": -1.0,
        "ang_vel_xy": -0.05,
        "base_height": -50.0,
        "action_rate": -0.005,
        "similar_to_default": -0.1,
    },
}

COMMAND = {
    "num_commands": 3,
    "lin_vel_x_range": [-0.6, 1.0],
    "lin_vel_y_range": [-0.4, 0.4],
    "ang_vel_range": [-1.0, 1.0],
    "zero_prob": 0.1,            # this share of commands is "stand still"
}

DOMAIN_RAND = {
    "friction_range": [0.3, 1.25],     # ratio on every link's geoms (unitree_mujoco: 0.4)
    "base_mass_shift": [-1.0, 2.0],    # kg on the trunk (6.92 kg); the Mid-360 and J4012 ride there
    "push_interval_s": 8.0,
    "push_vel_xy": 0.5,                # m/s added to the trunk
    # Per env, per joint.
    "armature_range": [0.005, 0.03],
    "joint_damping_range": [0.0, 0.2],
    "joint_frictionloss_range": [0.0, 0.3],
    # One value for every env (Genesis sets it per geom, not per env), drawn
    # again every second. 0.02 here resists spin less than unitree_mujoco's
    # 0.02 does (v2 turns 0.74 vs 0.56 of 0.8); 0.1 resists more (0.36).
    "foot_friction_torsional_range": [0.02, 0.1],
    "torsional_resample_s": 1.0,
    # Per env, all joints: the motors' gains are not exactly what is sent.
    "kp_scale": [0.8, 1.2],
    "kd_scale": [0.8, 1.2],
}

TRAIN = {
    "algorithm": {
        "class_name": "PPO",
        "clip_param": 0.2,
        "desired_kl": 0.01,
        "entropy_coef": 0.01,
        "gamma": 0.99,
        "lam": 0.95,
        "learning_rate": 0.001,
        "max_grad_norm": 1.0,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "schedule": "adaptive",
        "use_clipped_value_loss": True,
        "value_loss_coef": 1.0,
    },
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    },
    "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu"},
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    "num_steps_per_env": 24,
    "save_interval": 100,
    "logger": "tensorboard",
}


def get_cfgs(run_name):
    """Fresh copies, so an env that scales its rewards cannot change these."""
    train = copy.deepcopy(TRAIN)
    train["run_name"] = run_name
    return {
        "env": copy.deepcopy(ENV),
        "obs": copy.deepcopy(OBS),
        "reward": copy.deepcopy(REWARD),
        "command": copy.deepcopy(COMMAND),
        "domain_rand": copy.deepcopy(DOMAIN_RAND),
        "train": train,
    }
