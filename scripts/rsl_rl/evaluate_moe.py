"""Evaluate MoE and distilled MLP checkpoints on the same four-family terrain."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rsl_rl")))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint_path", required=True)
parser.add_argument("--policy_type", choices=("moe", "mlp"), required=True)
parser.add_argument("--task", default="Isaac-Limx-SF-TRON2A-MoE-Play-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--episodes_per_skill", type=int, default=100)
parser.add_argument("--max_steps", type=int, default=6000)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--output", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runner import OnPolicyRunner
from rsl_rl.modules.moe_actor_critic import EXPERT_NAMES

import bipedal_locomotion.tasks  # noqa: F401,E402
from bipedal_locomotion.tasks.locomotion.agents.limx_rsl_rl_ppo_cfg import (
    SF_TRON2AMoEPPORunnerCfg,
    SF_TRON2AMultiTeacherRunnerCfg,
)


def main() -> None:
    if args.num_envs % 8 or args.episodes_per_skill <= 0 or args.max_steps <= 0:
        raise ValueError("num_envs must be divisible by 8; episode and step limits must be positive")
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    agent_cfg = SF_TRON2AMoEPPORunnerCfg() if args.policy_type == "moe" else SF_TRON2AMultiTeacherRunnerCfg()
    agent_cfg.device = args.device
    env = gym.make(args.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(os.path.abspath(args.checkpoint_path))
    policy = runner.get_inference_policy(device=args.device)
    encoder = runner.get_inference_encoder(device=args.device)
    observations = env.get_observations()
    episode_rewards = torch.zeros(env.num_envs, device=args.device)
    episode_count = torch.zeros(len(EXPERT_NAMES), device=args.device)
    timeout_count = torch.zeros_like(episode_count)
    reward_sum = torch.zeros_like(episode_count)
    gate_weight_sum = torch.zeros(len(EXPERT_NAMES), len(EXPERT_NAMES), device=args.device)
    gate_sample_count = torch.zeros_like(episode_count)

    with torch.inference_mode():
        for step in range(args.max_steps):
            obs = observations["policy"].to(args.device)
            history = observations["obsHistory"].flatten(start_dim=1).to(args.device)
            commands = observations["commands"].to(args.device)
            skill_ids = observations["teacher"].flatten().to(args.device, dtype=torch.long)
            actions = policy(torch.cat((encoder(history), obs, commands), dim=-1))
            if args.policy_type == "moe":
                weights = runner.alg.actor_critic.actor.last_gate_weights
                gate_weight_sum.index_add_(0, skill_ids, weights)
                gate_sample_count += torch.bincount(skill_ids, minlength=len(EXPERT_NAMES))
            observations, rewards, dones, infos = env.step(actions)
            episode_rewards += rewards.flatten()
            ended = dones.flatten().bool()
            timeouts = infos.get("time_outs", torch.zeros_like(ended)).flatten().to(args.device).bool()
            for skill_id in range(len(EXPERT_NAMES)):
                skill_ended = ended & (skill_ids == skill_id)
                needed = max(0, args.episodes_per_skill - int(episode_count[skill_id].item()))
                selected = torch.nonzero(skill_ended, as_tuple=False).flatten()[:needed]
                episode_count[skill_id] += len(selected)
                timeout_count[skill_id] += timeouts[selected].sum()
                reward_sum[skill_id] += episode_rewards[selected].sum()
            episode_rewards[ended] = 0.0
            if bool((episode_count >= args.episodes_per_skill).all()):
                break

    results = {"checkpoint": os.path.abspath(args.checkpoint_path), "policy_type": args.policy_type, "seed": args.seed, "steps": step + 1, "skills": {}}
    for skill_id, name in enumerate(EXPERT_NAMES):
        count = int(episode_count[skill_id].item())
        data = {
            "episodes": count,
            "timeout_fraction": float((timeout_count[skill_id] / max(count, 1)).item()),
            "mean_episode_reward": float((reward_sum[skill_id] / max(count, 1)).item()),
        }
        if args.policy_type == "moe":
            data["mean_gate_weights"] = (
                gate_weight_sum[skill_id] / gate_sample_count[skill_id].clamp_min(1)
            ).tolist()
        results["skills"][name] = data
    print(json.dumps(results, indent=2), flush=True)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as stream:
            json.dump(results, stream, indent=2)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
