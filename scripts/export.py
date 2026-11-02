"""Export a trained run for go2_board: policy.pt, policy.onnx, policy_spec.json.

  python scripts/export.py --run go2_flat_v1            # the last checkpoint
  python scripts/export.py --run go2_flat_v1 --ckpt 500

Writes logs/<run>/exported/. Copy that folder to
go2_board/policies/<run>/ (not in git).
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_train import export  # noqa: E402
from go2_train.env import Go2Env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", type=int, default=None, help="default: the highest model_<i>.pt")
a = p.parse_args()

log_dir = os.path.join("logs", a.run)
with open(os.path.join(log_dir, "cfgs.json")) as f:
    cfgs = json.load(f)
if a.ckpt is None:
    a.ckpt = max(int(re.search(r"model_(\d+)\.pt", m).group(1))
                 for m in glob.glob(os.path.join(log_dir, "model_*.pt")))
ckpt = os.path.join(log_dir, f"model_{a.ckpt}.pt")

gs.init(backend=gs.cpu, logging_level="warning")
env = Go2Env(1, cfgs, randomize=False)      # samples without noise
runner = OnPolicyRunner(env, cfgs["train"], log_dir, device=gs.device)
runner.load(ckpt)
out = os.path.join(log_dir, "exported")
worst = export.write(runner, env, cfgs, a.run, a.ckpt, out)
print(f"{ckpt} -> {out}/  (policy.pt matches the live policy to {worst:.1e})")
