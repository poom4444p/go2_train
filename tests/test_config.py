"""The numbers the board relies on, checked without Genesis."""
from go2_train import config

# go2_board/go2.py: Q_MIN / Q_MAX, from unitree_mujoco's go2.xml.
HIP = (-1.0472, 1.0472)
FRONT_THIGH = (-1.5708, 3.4907)
BACK_THIGH = (-0.5236, 4.5379)
CALF = (-2.7227, -0.83776)


def test_joint_order_is_the_boards():
    expect = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL")
              for part in ("hip", "thigh", "calf")]
    assert config.JOINT_NAMES == expect
    assert set(config.DEFAULT_JOINT_ANGLES) == set(expect)


def test_default_pose_inside_joint_ranges():
    for name, q in config.DEFAULT_JOINT_ANGLES.items():
        leg, part = name.split("_")[:2]
        lo, hi = {"hip": HIP, "calf": CALF,
                  "thigh": FRONT_THIGH if leg in ("FR", "FL") else BACK_THIGH}[part]
        assert lo + 0.05 < q < hi - 0.05, name


def test_observation_is_45():
    assert config.OBS_SIZE == 45
    assert [n for n, _ in config.OBS_LAYOUT][-1] == "last_action"


def test_commands_include_standing_and_every_direction():
    c = config.COMMAND
    for key in ("lin_vel_x_range", "lin_vel_y_range", "ang_vel_range"):
        lo, hi = c[key]
        assert lo < 0 < hi, key
    assert 0 < c["zero_prob"] < 1


def test_policy_rate_divides_board_rate():
    board_dt = 0.002
    assert abs(config.POLICY_DT / board_dt - round(config.POLICY_DT / board_dt)) < 1e-9


def test_cfgs_are_copies():
    a = config.get_cfgs("x")
    a["reward"]["reward_scales"]["tracking_lin_vel"] = 99
    assert config.get_cfgs("y")["reward"]["reward_scales"]["tracking_lin_vel"] == 1.0


def test_joint_dynamics_are_the_go2s_not_genesis_defaults():
    e, r = config.ENV, config.DOMAIN_RAND
    assert e["tau_max"] == [23.7, 23.7, 45.43] * 4
    assert e["armature"] < 0.05                       # Genesis' default is 0.1
    for key, nominal in (("armature_range", e["armature"]), ("joint_damping_range", e["joint_damping"]),
                         ("joint_frictionloss_range", e["joint_frictionloss"])):
        lo, hi = r[key]
        assert lo <= nominal <= hi, key
    assert r["friction_range"][0] <= 0.4              # unitree_mujoco's foot friction
