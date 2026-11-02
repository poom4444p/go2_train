"""Watch a trained run walk, with one fixed command.

  python scripts/play.py --run go2_flat_v1 --cmd 0.5 0 0     # forward 0.5 m/s
  python scripts/play.py --run go2_flat_v1 --cmd 0 0 0.8     # turn on the spot
  python scripts/play.py --run go2_flat_v1 --cmd 0 0 0       # stand still

Ctrl+C in the terminal to stop.
"""
import argparse
import glob
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_train.env import Go2Env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", type=int, default=None)
p.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0.0, 0.0], metavar=("VX", "VY", "W"))
a = p.parse_args()

log_dir = os.path.join("logs", a.run)
with open(os.path.join(log_dir, "cfgs.json")) as f:
    cfgs = json.load(f)
if a.ckpt is None:
    a.ckpt = max(int(re.search(r"model_(\d+)\.pt", m).group(1))
                 for m in glob.glob(os.path.join(log_dir, "model_*.pt")))
cfgs["reward"]["reward_scales"] = {}

gs.init(backend=gs.cpu, logging_level="warning")
env = Go2Env(1, cfgs, show_viewer=True, randomize=False)
runner = OnPolicyRunner(env, cfgs["train"], log_dir, device=gs.device)
runner.load(os.path.join(log_dir, f"model_{a.ckpt}.pt"))
policy = runner.get_inference_policy(device=gs.device)

env.set_commands(a.cmd)
obs = env.reset()
with torch.no_grad():
    while True:
        obs, _, _, _ = env.step(policy(obs))
