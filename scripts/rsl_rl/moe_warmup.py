"""Initialize four MoE experts and fit only their deployable gate offline."""

from __future__ import annotations

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rsl_rl")))

import torch
import torch.nn.functional as F

from rsl_rl.modules.moe_actor_critic import EXPERT_NAMES, MoEActorCritic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in EXPERT_NAMES:
        parser.add_argument(f"--teacher_{name}", required=True)
    parser.add_argument("--replay", required=True, help="Balanced teacher_replay.pt from distillation.")
    parser.add_argument("--output", required=True, help="MoE checkpoint for PPO resume.")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1.0e-4)
    parser.add_argument("--routing_coef", type=float, default=0.0)
    parser.add_argument("--height_scan_dim", type=int, default=187)
    parser.add_argument("--relief_start", type=float, default=0.03)
    parser.add_argument("--relief_full", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.updates <= 0 or args.batch_size < len(EXPERT_NAMES) or args.learning_rate <= 0:
        parser.error("updates and learning_rate must be positive; batch_size must be at least four")
    if args.routing_coef < 0 or args.height_scan_dim <= 1 or not 0 <= args.relief_start < args.relief_full:
        parser.error("routing_coef and relief_start must be non-negative; scan_dim > 1 and relief_full > relief_start")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    paths = {name: os.path.abspath(getattr(args, f"teacher_{name}")) for name in EXPERT_NAMES}
    replay = torch.load(args.replay, map_location="cpu")
    required = {"obs", "history", "commands", "actions", "skill_ids"}
    if required - set(replay):
        raise KeyError(f"Replay is missing {sorted(required - set(replay))}")
    sizes = {key: replay[key].shape[0] for key in required}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Inconsistent replay lengths: {sizes}")
    if any(replay[key].ndim != 2 for key in ("obs", "history", "commands", "actions")):
        raise ValueError("Replay observation and action tensors must be two-dimensional")
    skill_ids = replay["skill_ids"].flatten().to(dtype=torch.long)
    if not torch.isin(skill_ids, torch.arange(len(EXPERT_NAMES))).all():
        raise ValueError("Replay contains an unknown skill id")
    train_indices, validation_indices = {}, {}
    for skill_id in range(len(EXPERT_NAMES)):
        indices = torch.nonzero(skill_ids == skill_id, as_tuple=False).flatten()
        if len(indices) < 10:
            raise ValueError(f"Skill {EXPERT_NAMES[skill_id]} needs at least ten replay samples")
        indices = indices[torch.randperm(len(indices))]
        n_validation = max(1, len(indices) // 10)
        validation_indices[skill_id] = indices[:n_validation]
        train_indices[skill_id] = indices[n_validation:]

    continuous = torch.load(paths["continuous"], map_location="cpu")
    critic_dim = continuous["model_state_dict"]["critic.0.weight"].shape[1]
    obs_dim = replay["obs"].shape[1]
    if args.height_scan_dim >= obs_dim:
        raise ValueError("height_scan_dim must be smaller than policy observation dimension")
    history_dim = replay["history"].shape[1]
    command_dim = replay["commands"].shape[1]
    action_dim = replay["actions"].shape[1]
    model = MoEActorCritic(
        history_dim + obs_dim + command_dim,
        critic_dim,
        action_dim,
        history_dim=history_dim,
        command_dim=command_dim,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        gate_hidden_dims=[128, 64],
        activation="elu",
    ).to(device)
    model.load_experts(paths)
    model.eval()
    model.actor.gate.train()
    optimizer = torch.optim.Adam(model.actor.gate.parameters(), lr=args.learning_rate)

    def sampled_batch(index_by_skill: dict[int, torch.Tensor], per_skill: int):
        indices = torch.cat(
            [values[torch.randint(len(values), (per_skill,))] for values in index_by_skill.values()]
        )
        inputs = torch.cat(
            (replay["history"][indices], replay["obs"][indices], replay["commands"][indices]), dim=1
        ).to(device)
        return inputs, replay["actions"][indices].to(device), skill_ids[indices].to(device)

    def routing_targets(inputs: torch.Tensor, selected_skills: torch.Tensor) -> torch.Tensor:
        # PolicyCfg puts the clipped, 5x scaled height scan last. This is the
        # deployable counterpart of the runner's unscaled terrain_route group.
        obs = inputs[:, history_dim : history_dim + obs_dim]
        profile = obs[:, -args.height_scan_dim:] / 5.0
        relief = profile.amax(dim=1) - profile.amin(dim=1)
        specialist_weight = ((relief - args.relief_start) / (args.relief_full - args.relief_start)).clamp(0, 1)
        specialist_weight = torch.where(selected_skills == 0, 0.0, specialist_weight)
        targets = torch.zeros(inputs.shape[0], len(EXPERT_NAMES), device=device)
        targets[:, 0] = 1.0 - specialist_weight
        targets.scatter_add_(1, selected_skills.unsqueeze(1), specialist_weight.unsqueeze(1))
        return targets

    best_error = float("inf")
    best_gate = None
    per_skill = max(1, args.batch_size // len(EXPERT_NAMES))
    for update in range(1, args.updates + 1):
        inputs, targets, selected_skills = sampled_batch(train_indices, per_skill)
        predictions = model.actor(inputs)
        action_loss = F.smooth_l1_loss(predictions, targets)
        gate_inputs = inputs[:, history_dim:]
        gate_log_prob = F.log_softmax(model.actor.gate(gate_inputs), dim=-1)
        target_weights = routing_targets(inputs, selected_skills)
        routing_loss = -(target_weights * gate_log_prob).sum(dim=-1).mean()
        loss = action_loss + args.routing_coef * routing_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.gate.parameters(), 1.0)
        optimizer.step()
        if update == 1 or update % 100 == 0 or update == args.updates:
            with torch.no_grad():
                validation_input, validation_targets, _ = sampled_batch(validation_indices, per_skill)
                validation_error = F.smooth_l1_loss(model.actor(validation_input), validation_targets).item()
            print(
                f"[gate {update:05d}] action={action_loss.item():.6f} "
                f"routing={routing_loss.item():.6f} validation_action={validation_error:.6f}",
                flush=True,
            )
            if validation_error < best_error:
                best_error = validation_error
                best_gate = copy.deepcopy(model.actor.gate.state_dict())

    model.actor.gate.load_state_dict(best_gate)
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": {},  # IdentityEncoder has no parameters.
            "iter": 0,
            "infos": {
                "training_type": "moe_gate_warmup",
                "teacher_names": EXPERT_NAMES,
                "teacher_checkpoints": paths,
                "obs_dim": obs_dim,
                "history_dim": history_dim,
                "command_dim": command_dim,
                "action_dim": action_dim,
                "critic_dim": critic_dim,
                "validation_error": best_error,
                "routing_coef": args.routing_coef,
                "height_scan_dim": args.height_scan_dim,
            },
        },
        output,
    )
    print(f"[INFO] Saved MoE warmup checkpoint: {output}", flush=True)


if __name__ == "__main__":
    main()
