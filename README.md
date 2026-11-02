# go2_train

The Go2's walking policy, trained on the Mac: Genesis on Metal, PPO from
rsl_rl. It never goes on the dog. What comes out is the files that
go2_board's walking controller loads.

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
cd ~/Work/unitree/go2_train
python scripts/train.py --run smoke --iters 5 --envs 256   # starts at all? ~1 min
python scripts/train.py --run go2_flat_v1                  # 1000 iterations, ~20-30 min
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

In unitree_mujoco it no longer spins, but does not move either (|v| < 0.06
for every command), tilting to 30 deg: the front shins drag on the floor
within 2 s of walking. Not ready.

`go2_flat_v3` (1000 iterations, 35 min): v2 plus feet air time (+1.0),
swing clearance at 8 cm (-1.0) and slip (-0.1). In Genesis it tracks every
command (vx +0.48 / +1.00 / -0.48, vy +0.25, w +0.78, standing still) without
a fall; air time stays below its 0.5 s target (the reward ends at -0.05).
In unitree_mujoco it barely moves at 0.5 m/s and falls at 1.0 m/s.

What has been ruled out as the cause, with go2_board's
`tools/sim2sim_mujoco.py` and side-by-side checks:
- the board's observation: matches Genesis' to 1e-7 from the same state;
- the joints' response: with the base held, a 0.3 rad step on thigh and
  calf follows the same curve in both (within 0.03 rad over 200 ms);
- MuJoCo's foot friction (0.4 vs 1.0), its torsional/rolling friction
  (condim 6 vs 3), joint friction, and self-collision: none changes it.
Left: the contact model itself, and the two models' mass and geometry.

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
  robot's own delay. The board applies the current one.

## Not yet

- Joint-level randomization (kp, kd, motor strength, encoder offsets).
- Rough terrain or stairs: flat floor only.
- A feet-air-time / foot-clearance reward: without one the gait shuffles,
  and a shuffle depends on contact details that differ between simulators.
- Sim-to-sim: running the exported policy in unitree_mujoco through
  go2_board before the real dog.
