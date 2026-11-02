"""Train a Go2 walking policy on this Mac (Metal) or any GPU.

  python scripts/train.py --run go2_flat_v1                 # 1000 iterations, ~20-30 min on an M5
  python scripts/train.py --run smoke --iters 5 --envs 256  # does it start at all
  python scripts/train.py --run go2_flat_v4 --iters 400 --resume logs/go2_flat_v2/model_999.pt

Writes logs/<run>/: cfgs.json, model_<i>.pt every 100 iterations, tensorboard
events. Then scripts/export.py --run <run>.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_train.config import get_cfgs  # noqa: E402
from go2_train.env import Go2Env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="name; the log directory is logs/<run>")
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=1000)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--no-rand", action="store_true", help="no domain randomization or noise")
p.add_argument("--force", action="store_true", help="overwrite logs/<run>")
p.add_argument("--resume", default=None, help="start from this checkpoint (same network); --iters more")
a = p.parse_args()

log_dir = os.path.join("logs", a.run)
if os.path.exists(log_dir):
    if not a.force:
        sys.exit(f"{log_dir} exists; pick another --run or pass --force")
    shutil.rmtree(log_dir)
os.makedirs(log_dir)

cfgs = get_cfgs(a.run)
cfgs["randomize"] = not a.no_rand
cfgs["resumed_from"] = a.resume
with open(os.path.join(log_dir, "cfgs.json"), "w") as f:
    json.dump(cfgs, f, indent=2)

gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=a.seed, performance_mode=True)
env = Go2Env(a.envs, cfgs, randomize=not a.no_rand)
runner = OnPolicyRunner(env, cfgs["train"], log_dir, device=gs.device)
if a.resume:
    runner.load(a.resume)
    print(f"resumed from {a.resume} at iteration {runner.current_learning_iteration}", flush=True)
runner.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True)
