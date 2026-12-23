"""A trained run, as the files go2_board loads.

  policy.pt         TorchScript: obs (1, 45) -> action (1, 12)
  policy.npz        the same network as numpy arrays: what go2_board runs
  policy.onnx       the same network, for onnxruntime / TensorRT if ever needed
  policy_spec.json  every number the board needs to build the observation and
                    use the action, plus (obs, action) pairs to check it loaded
                    the same network
"""
import json
import os

import torch

from go2_train import config


def spec(cfgs, run_name, iteration, samples):
    env, obs, cmd = cfgs["env"], cfgs["obs"], cfgs["command"]
    s = obs["obs_scales"]
    scales = {
        "base_ang_vel": [s["ang_vel"]] * 3,
        "projected_gravity": [1.0] * 3,
        "commands": [s["lin_vel"], s["lin_vel"], s["ang_vel"]],
        "dof_pos_minus_default": [s["dof_pos"]] * 12,
        "dof_vel": [s["dof_vel"]] * 12,
        "last_action": [1.0] * 12,
    }
    return {
        "format": "go2_train/1",
        "trainer": "genesis-world 1.4.5, rsl-rl-lib 5",
        "run": run_name,
        "iteration": iteration,
        "joint_names": env["joint_names"],
        "default_joint_angles": [env["default_joint_angles"][n] for n in env["joint_names"]],
        "kp": env["kp"],
        "kd": env["kd"],
        "policy_dt": config.POLICY_DT,
        "sim_dt": config.POLICY_DT / config.SUBSTEPS,
        "action": {
            "target": "q_target = default_joint_angles + scale * clip(action, -clip, clip)",
            "scale": env["action_scale"],
            "clip": env["clip_actions"],
            # In training the sim applied the previous action, standing in for
            # the real robot's own delay. The board does the same if this is set.
            "trained_with_one_step_latency": env["simulate_action_latency"],
        },
        "observation": [
            {"name": name, "size": n, "scale": scales[name]} for name, n in config.OBS_LAYOUT
        ],
        "observation_size": config.OBS_SIZE,
        "observation_notes": {
            "base_ang_vel": "rad/s in the trunk frame",
            "projected_gravity": "(0, 0, -1) rotated into the trunk frame",
            "commands": "vx, vy in m/s, w in rad/s",
            "last_action": "the policy's own previous output after clip, before scale; zeros on start",
        },
        "commands": {
            "vx": cmd["lin_vel_x_range"],
            "vy": cmd["lin_vel_y_range"],
            "w": cmd["ang_vel_range"],
        },
        "trained_dynamics": {
            "nominal": {k: env[k] for k in ("tau_max", "armature", "joint_damping", "joint_frictionloss",
                                              "foot_friction_torsional") if k in env},
            "randomized": cfgs["domain_rand"] if cfgs.get("randomize", True) else None,
        },
        "samples": samples,
    }


def collect_samples(env, policy, n=5, steps_between=10, command=(0.5, 0.0, 0.0)):
    """(obs, action) pairs from a noise-free env walking at `command`."""
    env.set_commands(command)
    obs = env.reset()
    out = []
    with torch.no_grad():
        for i in range(n * steps_between):
            act = policy(obs)
            if i % steps_between == steps_between - 1:
                out.append({"obs": obs["policy"][0].cpu().tolist(), "action": act[0].cpu().tolist()})
            obs, _, _, _ = env.step(act)
    return out


def check_jit(path, samples, atol=1e-4):
    """Load policy.pt the way the board will and compare with the samples."""
    net = torch.jit.load(path, map_location="cpu")
    worst = 0.0
    for s in samples:
        a = net(torch.tensor([s["obs"]], dtype=torch.float32))[0]
        worst = max(worst, float((a - torch.tensor(s["action"])).abs().max()))
    if worst > atol:
        raise RuntimeError(f"policy.pt differs from the live policy by {worst:.2e}")
    return worst


def mlp_numpy(weights, obs):
    """The policy in numpy: what go2_board runs. ELU between layers, none after."""
    import numpy as np

    x = np.asarray(obs, np.float32)
    n = len([k for k in weights if k.startswith("w")])
    for i in range(n):
        x = x @ weights[f"w{i}"].T + weights[f"b{i}"]
        if i < n - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x


def write_npz(jit_path, npz_path, samples, atol=1e-4):
    """policy.pt's MLP weights as w0, b0, ... w3, b3, checked against the samples."""
    import numpy as np

    net = torch.jit.load(jit_path, map_location="cpu")
    sd = net.state_dict()
    if any(k.startswith("obs_normalizer.") for k in sd):
        raise RuntimeError("the policy normalizes its observations; policy.npz does not carry that")
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = sd[f"mlp.{layer}.weight"].numpy().astype(np.float32)
        weights[f"b{i}"] = sd[f"mlp.{layer}.bias"].numpy().astype(np.float32)
    worst = max(float(np.abs(mlp_numpy(weights, s["obs"]) - np.asarray(s["action"])).max()) for s in samples)
    if worst > atol:
        raise RuntimeError(f"policy.npz differs from the live policy by {worst:.2e}")
    np.savez(npz_path, **weights)
    return worst


def _inline_onnx(path):
    """torch.onnx puts the weights in policy.onnx.data; keep one file instead."""
    import onnx

    model = onnx.load(path)                     # pulls in policy.onnx.data
    onnx.save_model(model, path, save_as_external_data=False)
    onnx.checker.check_model(path)
    data = path + ".data"
    if os.path.exists(data):
        os.remove(data)


def write(runner, env, cfgs, run_name, iteration, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    policy = runner.get_inference_policy(device=env.device)
    samples = collect_samples(env, policy)
    runner.export_policy_to_jit(out_dir, "policy.pt")
    runner.export_policy_to_onnx(out_dir, "policy.onnx")
    _inline_onnx(os.path.join(out_dir, "policy.onnx"))
    worst = check_jit(os.path.join(out_dir, "policy.pt"), samples)
    worst = max(worst, write_npz(os.path.join(out_dir, "policy.pt"),
                                 os.path.join(out_dir, "policy.npz"), samples))
    with open(os.path.join(out_dir, "policy_spec.json"), "w") as f:
        json.dump(spec(cfgs, run_name, iteration, samples), f, indent=2)
    return worst
