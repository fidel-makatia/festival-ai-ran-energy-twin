"""PPO controller (Stable-Baselines3) trained in the fast surrogate on the 24 training days.

Observation: time of day, per-zone counts / 15-min forecasts / published schedule, per small cell state, wake
timer, load, users and failures, per macro sector tilt and load, last step's QoS. Action: per small cell
{on, light sleep, deep sleep} and per macro sector tilt (MultiDiscrete). Reward: -energy/E_ref - lam x share of
users below QoS - mu x switches. Training days are randomised: a random training day with each zone's crowd scaled
by U(0.85, 1.25). Test days are never seen.

Run:  python 07_agents/train_ppo.py [--steps N] [--no-tilt]
"""
import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # workers must not fight each other (or a render) for cores

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "06_env")); sys.path.insert(0, str(ROOT / "07_agents"))
from common.cfg import load_config, p, save_json  # noqa: E402


def make_env(rank, control_tilt):
    def f():
        from env import RanEnv
        return RanEnv(control_tilt=control_tilt, seed=1000 + rank)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--no-tilt", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    import torch
    torch.set_num_threads(2)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    n_envs = cfg["rl"]["n_envs"]
    steps = a.steps or cfg["rl"]["timesteps"]
    env = VecMonitor(SubprocVecEnv([make_env(i, not a.no_tilt) for i in range(n_envs)]))
    model = PPO("MlpPolicy", env, n_steps=252, batch_size=504, n_epochs=10, learning_rate=3e-4, gamma=0.97,
                gae_lambda=0.95, ent_coef=0.005, clip_range=0.2, policy_kwargs={"net_arch": [256, 256]},
                seed=cfg["seed"], device="cpu", verbose=0)
    t0 = time.time()
    chunk = 20_016                  # ~10 rollouts of n_envs x 252 steps
    done = 0
    hist = []
    while done < steps:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        ep = [e["r"] for e in model.ep_info_buffer] if model.ep_info_buffer else [np.nan]
        hist.append({"steps": done, "ep_reward_mean": float(np.mean(ep)), "minutes": (time.time() - t0) / 60})
        print(f"  {done:>8d} steps  mean episode reward {np.mean(ep):8.2f}  {(time.time() - t0) / 60:.1f} min", flush=True)
    name = "ppo_notilt" if a.no_tilt else "ppo"
    model.save(p(f"07_agents/{name}.zip"))
    save_json({"history": hist, "steps": steps, "n_envs": n_envs, "control_tilt": not a.no_tilt,
               "steps_per_s": steps / (time.time() - t0)}, f"07_agents/{name}_train.json")
    print(f"saved {name}.zip, {steps / (time.time() - t0):.0f} env steps/s")
    env.close()


if __name__ == "__main__":
    main()
