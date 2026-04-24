from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class MLPConfig:
    """
    Configuration for a fully connected neural network.

    Attributes:
        input_dim: Dimension of the input vector.
        output_dim: Dimension of the output vector.
        hidden_dim: Number of neurons in each hidden layer.
        num_hidden_layers: Number of hidden layers.
        activation: Activation function name.
    """

    input_dim: int = 2
    output_dim: int = 1
    hidden_dim: int = 64
    num_hidden_layers: int = 4
    activation: str = "tanh"


class MLP(nn.Module):
    """
    Simple fully connected neural network used as a PINN approximator.

    The network maps normalized inputs, such as (S, tau), to an option price.
    Smooth activations such as tanh are preferred because PINNs require first
    and second derivatives through automatic differentiation.
    """

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()

        self.config = config
        activation = self._build_activation(config.activation)

        layers: list[nn.Module] = []

        layers.append(nn.Linear(config.input_dim, config.hidden_dim))
        layers.append(activation)

        for _ in range(config.num_hidden_layers):
            layers.append(nn.Linear(config.hidden_dim, config.hidden_dim))
            layers.append(self._build_activation(config.activation))

        layers.append(nn.Linear(config.hidden_dim, config.output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    @staticmethod
    def _build_activation(name: str) -> nn.Module:
        name = name.lower()

        if name == "tanh":
            return nn.Tanh()

        if name == "softplus":
            return nn.Softplus()

        if name == "relu":
            return nn.ReLU()

        raise ValueError(f"Unsupported activation function: {name}")