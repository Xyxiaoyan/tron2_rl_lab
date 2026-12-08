"""Four checkpoint-initialized locomotion experts with a deployable gate."""

from __future__ import annotations

import torch
import torch.nn as nn

from .actor_critic import ActorCritic, get_activation
from .mlp_encoder import MLP_Encoder


EXPERT_NAMES = ("continuous", "stairs", "obstacle", "gap")


class IdentityEncoder(nn.Module):
    """Pass history through the existing PPO storage and inference interface."""

    is_mlp_encoder = False
    is_vae = False

    def __init__(self, num_input_dim: int):
        super().__init__()
        self.num_input_dim = num_input_dim
        self.num_output_dim = num_input_dim

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return history

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        return history

    def inference(self, history: torch.Tensor) -> torch.Tensor:
        return history


class TeacherExpert(nn.Module):
    def __init__(
        self,
        history_dim: int,
        obs_dim: int,
        command_dim: int,
        num_actions: int,
        actor_hidden_dims: list[int],
        activation: str,
    ):
        super().__init__()
        self.encoder = MLP_Encoder(
            num_input_dim=history_dim,
            num_output_dim=3,
            hidden_dims=[256, 128],
            activation=activation,
        )
        dims = [obs_dim + self.encoder.num_output_dim + command_dim, *actor_hidden_dims, num_actions]
        layers = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(get_activation(activation))
        self.actor = nn.Sequential(*layers)

    def forward(self, history: torch.Tensor, obs: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(history)
        return self.actor(torch.cat((latent, obs, commands), dim=-1))

    def load_checkpoint(self, checkpoint: dict, name: str) -> None:
        if "model_state_dict" not in checkpoint or "encoder_state_dict" not in checkpoint:
            raise KeyError(f"{name} checkpoint is missing model or encoder weights")
        actor_weights = {
            key.removeprefix("actor."): value
            for key, value in checkpoint["model_state_dict"].items()
            if key.startswith("actor.")
        }
        self.actor.load_state_dict(actor_weights, strict=True)
        self.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=True)


class GatedExpertActor(nn.Module):
    """Softly blend expert action means; the gate sees only deployed observations."""

    def __init__(
        self,
        history_dim: int,
        obs_dim: int,
        command_dim: int,
        num_actions: int,
        actor_hidden_dims: list[int],
        activation: str,
        gate_hidden_dims: list[int],
    ):
        super().__init__()
        self.history_dim = history_dim
        self.obs_dim = obs_dim
        self.command_dim = command_dim
        self.experts = nn.ModuleList(
            TeacherExpert(history_dim, obs_dim, command_dim, num_actions, actor_hidden_dims, activation)
            for _ in EXPERT_NAMES
        )
        gate_dims = [obs_dim + command_dim, *gate_hidden_dims, len(EXPERT_NAMES)]
        gate_layers = []
        for index in range(len(gate_dims) - 1):
            gate_layers.append(nn.Linear(gate_dims[index], gate_dims[index + 1]))
            if index < len(gate_dims) - 2:
                gate_layers.append(get_activation(activation))
        self.gate = nn.Sequential(*gate_layers)
        final_linear = gate_layers[-1]
        assert isinstance(final_linear, nn.Linear)
        with torch.no_grad():
            final_linear.weight.zero_()
            final_linear.bias.zero_()
            final_linear.bias[0] = 3.0
        self.last_gate_weights: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        expected = self.history_dim + self.obs_dim + self.command_dim
        if inputs.shape[-1] != expected:
            raise ValueError(f"MoE actor expected {expected} inputs, got {inputs.shape[-1]}")
        history, obs, commands = torch.split(
            inputs, [self.history_dim, self.obs_dim, self.command_dim], dim=-1
        )
        weights = torch.softmax(self.gate(torch.cat((obs, commands), dim=-1)), dim=-1)
        self.last_gate_weights = weights.detach()
        actions = torch.stack(
            [expert(history, obs, commands) for expert in self.experts], dim=1
        )
        return (weights.unsqueeze(-1) * actions).sum(dim=1)

    def freeze_experts(self) -> None:
        for expert in self.experts:
            expert.requires_grad_(False)

    def unfreeze_experts(self) -> None:
        for expert in self.experts:
            expert.requires_grad_(True)


class MoEActorCritic(ActorCritic):
    """Keep the existing PPO Gaussian and critic with a four-expert actor mean."""

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        history_dim: int,
        command_dim: int,
        gate_hidden_dims: list[int] | None = None,
        actor_hidden_dims: list[int] | None = None,
        activation: str = "elu",
        **kwargs,
    ):
        actor_hidden_dims = actor_hidden_dims or [512, 256, 128]
        gate_hidden_dims = gate_hidden_dims or [128, 64]
        super().__init__(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=activation,
            **kwargs,
        )
        obs_dim = num_actor_obs - history_dim - command_dim
        if obs_dim <= 0:
            raise ValueError("MoE actor observation dimension must be positive")
        self.actor = GatedExpertActor(
            history_dim, obs_dim, command_dim, num_actions,
            actor_hidden_dims, activation, gate_hidden_dims,
        )
        self.actor.freeze_experts()

    def load_experts(self, paths: dict[str, str]) -> None:
        missing = set(EXPERT_NAMES) - set(paths)
        if missing:
            raise ValueError(f"Missing MoE teacher checkpoints: {sorted(missing)}")
        for index, name in enumerate(EXPERT_NAMES):
            checkpoint = torch.load(paths[name], map_location="cpu")
            expert = self.actor.experts[index]
            assert isinstance(expert, TeacherExpert)
            expert.load_checkpoint(checkpoint, name)
            if index == 0:
                critic_weights = {
                    key.removeprefix("critic."): value
                    for key, value in checkpoint["model_state_dict"].items()
                    if key.startswith("critic.")
                }
                self.critic.load_state_dict(critic_weights, strict=True)
                with torch.no_grad():
                    self.logstd.copy_(checkpoint["model_state_dict"]["logstd"])
        self.actor.freeze_experts()
