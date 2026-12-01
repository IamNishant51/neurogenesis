"""Next-state prediction head for M3 forward world-model evaluation.

Objective (`architecture/LEARNING_RULES.md` §5):
    L_pred = mean((x_{t+1} - f_theta(z_t, a_t))^2)
where z_t is the state/observation feature vector, a_t is the one-hot discrete
action vector, and x_{t+1} is the target next observation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neurogenesis.config.schema import PredictionConfig, SplitName

Transition = tuple[Sequence[float], int, Sequence[float]]


class NextStatePredictor(nn.Module):
    """Deterministic two-layer MLP predicting next observation x_{t+1} from (z_t, a_t)."""

    def __init__(
        self,
        state_dim: int,
        action_count: int,
        obs_dim: int,
        config: PredictionConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if state_dim < 1 or action_count < 1 or obs_dim < 1:
            raise ValueError("state_dim, action_count, and obs_dim must be >= 1.")
        self.state_dim = state_dim
        self.action_count = action_count
        self.obs_dim = obs_dim
        self.config = config or PredictionConfig()

        in_dim = state_dim + action_count
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.config.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.hidden_dim, obs_dim),
        )
        self._init_weights(seed)
        self._optimizer = torch.optim.Adam(self.parameters(), lr=self.config.learning_rate)
        self._trained_splits: set[str] = set()
        self._update_count: int = 0

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for module in self.net:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=0.1, generator=gen)
                    nn.init.zeros_(module.bias)

    def _encode_pair(self, state: Sequence[float] | Tensor, action: int) -> Tensor:
        if not isinstance(action, int) or isinstance(action, bool):
            raise TypeError(f"action must be an int, got {type(action).__name__}.")
        if not (0 <= action < self.action_count):
            raise ValueError(f"action {action} out of range [0, {self.action_count - 1}].")
        state_t = (
            state.detach().to(dtype=torch.float32)
            if isinstance(state, Tensor)
            else torch.tensor(state, dtype=torch.float32)
        )
        if state_t.ndim != 1 or state_t.shape[0] != self.state_dim:
            raise ValueError(
                f"Expected state shape ({self.state_dim},), got {tuple(state_t.shape)}."
            )
        action_one_hot = torch.zeros(self.action_count, dtype=torch.float32)
        action_one_hot[action] = 1.0
        return torch.cat([state_t, action_one_hot], dim=0).unsqueeze(0)

    def forward(self, state: Sequence[float] | Tensor, action: int) -> Tensor:
        """Return predicted next observation vector of shape `(obs_dim,)`."""
        features = self._encode_pair(state, action)
        out: Tensor = self.net(features)
        return out.squeeze(0)

    def predict(self, state: Sequence[float] | Tensor, action: int) -> Tensor:
        """Predict next observation strictly without gradient tracking."""
        with torch.no_grad():
            return self.forward(state, action)

    def _target_tensor(self, next_obs: Sequence[float] | Tensor) -> Tensor:
        target_t = (
            next_obs.detach().to(dtype=torch.float32)
            if isinstance(next_obs, Tensor)
            else torch.tensor(next_obs, dtype=torch.float32)
        )
        if target_t.ndim != 1 or target_t.shape[0] != self.obs_dim:
            raise ValueError(
                f"Expected next_obs shape ({self.obs_dim},), got {tuple(target_t.shape)}."
            )
        return target_t

    def prediction_error(
        self,
        state: Sequence[float] | Tensor,
        action: int,
        next_obs: Sequence[float] | Tensor,
    ) -> float:
        """Compute scalar MSE without modifying weights."""
        target_t = self._target_tensor(next_obs)
        with torch.no_grad():
            pred = self.forward(state, action)
            return float(F.mse_loss(pred, target_t).item())

    def update(
        self,
        state: Sequence[float] | Tensor,
        action: int,
        next_obs: Sequence[float] | Tensor,
        *,
        split: SplitName = "train",
    ) -> float:
        """Apply one Adam MSE step strictly on train split data; return pre-update MSE."""
        if split != "train":
            raise ValueError(
                f"NextStatePredictor.update only accepts split='train', got {split!r}."
            )
        self._trained_splits.add(split)
        self.train()
        target_t = self._target_tensor(next_obs)
        self._optimizer.zero_grad()
        pred = self.forward(state, action)
        loss = F.mse_loss(pred, target_t)
        pre_update_mse = float(loss.detach().item())
        loss.backward()  # type: ignore[no-untyped-call]
        self._optimizer.step()
        self._update_count += 1
        return pre_update_mse

    def evaluate_transitions(self, transitions: Sequence[Transition]) -> float:
        """Evaluate mean MSE over held-out transitions strictly read-only."""
        if not transitions:
            raise ValueError("transitions must be non-empty for prediction evaluation.")
        was_training = self.training
        self.eval()
        total_mse = 0.0
        try:
            with torch.no_grad():
                for state, action, next_obs in transitions:
                    total_mse += self.prediction_error(state, action, next_obs)
        finally:
            self.train(was_training)
        return total_mse / len(transitions)

    @property
    def trained_splits(self) -> tuple[str, ...]:
        """Splits ever seen during gradient updates."""
        return tuple(sorted(self._trained_splits))

    @property
    def update_count(self) -> int:
        """Number of optimizer steps applied to the prediction head."""
        return self._update_count

    def metadata(self) -> dict[str, Any]:
        """Serializable metadata describing prediction head parameters and training provenance."""
        return {
            "config": asdict(self.config),
            "update_count": self._update_count,
            "trained_splits": list(self.trained_splits),
        }

    def optimizer_state_dict(self) -> dict[str, Any]:
        """Expose optimizer state for deterministic learner checkpointing."""
        return self._optimizer.state_dict()

    def load_optimizer_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state during deterministic learner load."""
        self._optimizer.load_state_dict(state_dict)
