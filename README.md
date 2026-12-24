# go2_train

This trains the walking policy of the guide dog in
[cyberdog_jetson](https://github.com/poom4444p/cyberdog_jetson): Genesis on
the Mac's GPU, with PPO from rsl_rl. The training code never goes on the dog.
What comes out is the files that the walking controller in
`cyberdog_jetson/go2_board` loads. The policy in use is `go2_flat_v5`.
The training logs and models are not in this repo.

```
Mac (M5, Metal)                                             J4012
  scripts/train.py    4096 Go2s on a flat floor, ~1 s/iteration
        |  logs/<run>/model_<i>.pt
  scripts/export.py   -> logs/<run>/exported/   --copy-->   go2_board/policies/<run>/
                           policy_spec.json, policy.npz      WALK: vx, vy, w in,
                           (policy.pt, policy.onnx)          12 joint targets out at 50 Hz
```

| File | What |
|---|---|
| `go2_train/config.py` | Every number: joint order (go2_board's), default pose, kp/kd, observation layout, rewards, command ranges, domain randomization, PPO |
| `go2_train/env.py` | The env: Genesis' Go2 example, plus vx/vy/w and standing commands, friction, trunk mass, pushes, sensor noise |
| `go2_train/export.py` | `policy_spec.json` with (obs, action) samples; `policy.npz`, the MLP as numpy arrays (what go2_board runs, no torch on the J4012); `policy.pt` (TorchScript) and `policy.onnx` (one file). Checks `policy.pt` and `policy.npz` against the live policy |
| `scripts/train.py` | Train a run |
| `scripts/export.py` | Export a run's checkpoint |
| `scripts/play.py` | Watch a run walk at one fixed command |

## Run (Mac)

```
conda activate genesis                                  # python 3.11, genesis-world 1.4.5
cd go2_train
python scripts/train.py --run smoke --iters 5 --envs 256   # starts at all? ~1 min
python scripts/train.py --run go2_flat_v1                  # 1000 iterations, ~25-40 min
python scripts/train.py --run v6 --iters 400 --resume logs/go2_flat_v5/model_1797.pt   # fine-tune
python scripts/play.py --run go2_flat_v1 --cmd 0.5 0 0     # forward; --cmd 0 0 0.8 turns
python scripts/export.py --run go2_flat_v1
tensorboard --logdir logs                                  # rewards while it trains
python -m pytest -q
```

`--no-rand` trains without domain randomization (faster to learn, worse on
the real dog). `--force` overwrites a run of the same name.

The env setup the first time:

```
conda create -n genesis python=3.11
conda run -n genesis pip install genesis-world==1.4.5 "rsl-rl-lib>=5,<6" tensorboard pytest
```

## Runs

`go2_flat_v1` (1000 iterations, 4096 envs, randomized, 25 min on an M5).
Genesis, no noise, 10 s at each command, after the first 2 s:

| Command (vx, vy, w) | Got | Falls | Max tilt |
|---|---|---|---|
| 0.5, 0, 0 | vx +0.52 | 0 | 2.3 deg |
| 1.0, 0, 0 | vx +0.98 | 0 | 2.8 deg |
| -0.5, 0, 0 | vx -0.50 | 0 | 2.3 deg |
| 0, 0.3, 0 | vy +0.32 | 0 | 4.5 deg |
| 0, 0, 0.8 | w +0.80 | 0 | 1.8 deg |
| 0, 0, 0 | 0.00, 0.00, 0.01 | 0 | 2.4 deg |

Same simulator it trained in. In unitree_mujoco (go2_board's
`tools/sim2sim_mujoco.py`) it stays up but spins at -0.6 rad/s whatever it
is told: Genesis' default joint armature (0.1) is ten times the Go2 model's.

`go2_flat_v2` (1000 iterations, 37 min): the leg joints' armature, damping,
friction and torque limits set to unitree_mujoco's Go2 and randomized
around them, kp/kd +-20 %, floor friction down to 0.3. In Genesis:

| Command (vx, vy, w) | Got | Falls | Max tilt |
|---|---|---|---|
| 0.5, 0, 0 | vx +0.54 | 0 | 1.9 deg |
| 1.0, 0, 0 | vx +1.02 | 0 | 1.8 deg |
| -0.5, 0, 0 | vx -0.48 | 0 | 1.0 deg |
| 0, 0.3, 0 | vy +0.32 | 0 | 4.2 deg |
| 0, 0, 0.8 | w +0.77 | 0 | 3.6 deg |
| 0, 0, 0 | 0.00, 0.00, 0.00 | 0 | 4.3 deg |

In unitree_mujoco (flat floor, go2_board's `tools/sim2sim_mujoco.py`) it
walks: vx +0.56 / +1.04 / -0.54, vy +0.27, w +0.56 for 0.8, standing still,
tilt under 5 deg.

`go2_flat_v3` (1000 iterations, 35 min): v2 plus feet air time (+1.0),
swing clearance at 8 cm (-1.0) and slip (-0.1). In Genesis it tracks every
command; in unitree_mujoco a little worse than v2 (vx +0.43 for 0.5, vy
+0.16 for 0.3, w +0.49 for 0.8).

v3 was trained because v2 seemed to drag its shins in unitree_mujoco. It
did not: that scene has 8 cm bars at x = 1.2 and 1.6 m and stairs from
2.3 m, and every forward run walked into the first bar. Found by starting
MuJoCo from Genesis' recorded state and replaying the same targets: the
two agree step for step until a foot meets the bar.

`go2_flat_v4` (v2 + 400 iterations, `--resume`, 20 min): torsional friction
at the feet, 0.02. In unitree_mujoco it turns no better than v2 (+0.56 for
0.8): Genesis' 0.02 barely resists spin (v2 in Genesis: +0.77 at 0, +0.74
at 0.02, +0.36 at 0.1), MuJoCo's 0.02 resists about as much as Genesis' 0.05.

`go2_flat_v5` (v4 + 400 iterations, 19 min): torsional friction drawn from
0.02-0.1 every second, one value for all envs. In unitree_mujoco: vx +0.53 /
+1.03 / -0.61, vy +0.28, **w +0.72 for 0.8**, standing still, tilt under
4.5 deg; turning +0.97 with MuJoCo's torsional friction off, +0.62 on 0.8
floor friction. **This is the policy to use.**

## What the board must copy

`policy_spec.json` holds all of it; the board reads it, never these notes.

- Observation, 45 floats, in this order: trunk angular velocity x 0.25,
  gravity in the trunk frame, command (vx x 2, vy x 2, w x 0.25), joint
  position minus default, joint velocity x 0.05, the previous action.
  No linear velocity and no height scan: the board has neither.
- Action, 12 floats in the board's joint order:
  `q_target = default + 0.25 * action`, with kp 20, kd 0.5. These gains are
  not go2_board's STAND gains (60, 5); WALK must switch to them.
- 50 Hz: every 10th tick of the 500 Hz loop.
- The default pose (thighs 0.8 front, 1.0 back, calves -1.5) is not
  go2_board's STAND; WALK has to blend from one to the other before the
  policy takes over.
- Training applied each action one step late, standing in for the real
  robot's own delay. The board does the same when the spec says so
  (`trained_with_one_step_latency`).

## Not yet

- Joint-level randomization (kp, kd, motor strength, encoder offsets).
- Rough terrain or stairs: flat floor only.
- The real dog: the policy has only walked in Genesis and MuJoCo.
