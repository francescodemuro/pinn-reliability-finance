from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from pinn_reliability.models.mlp import MLP, MLPConfig
from pinn_reliability.pde.black_scholes import (
    black_scholes_residual,
    european_call_payoff,
)


class ScaledPINN(nn.Module):
    """
    Wrapper around a neural network that normalizes the input spot price and
    rescales the output price.

    The internal network receives:
        x = (S / K, tau)

    and returns a normalized option price. The final output is multiplied by K.
    """

    def __init__(self, base_model: nn.Module, strike: float) -> None:
        super().__init__()
        self.base_model = base_model
        self.strike = strike

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        spot = inputs[:, [0]]
        tau = inputs[:, [1]]

        spot_scaled = spot / self.strike
        scaled_inputs = torch.cat([spot_scaled, tau], dim=1)

        normalized_price = self.base_model(scaled_inputs)

        return self.strike * normalized_price


def sample_interior_points(
    n_samples: int,
    spot_min: float,
    spot_max: float,
    tau_min: float,
    tau_max: float,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    spot = spot_min + (spot_max - spot_min) * torch.rand(n_samples, 1, device=device)
    tau = tau_min + (tau_max - tau_min) * torch.rand(n_samples, 1, device=device)
    return spot, tau


def sample_terminal_points(
    n_samples: int,
    spot_min: float,
    spot_max: float,
    device: str,
) -> torch.Tensor:
    return spot_min + (spot_max - spot_min) * torch.rand(n_samples, 1, device=device)


def train() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    checkpoint_dir = Path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = checkpoint_dir / "bs_pinn_improved_best.pt"
    last_checkpoint_path = checkpoint_dir / "bs_pinn_improved_last.pt"

    strike = 100.0
    rate = 0.03
    volatility = 0.20

    spot_min = 50.0
    spot_max = 150.0
    tau_min = 0.01
    tau_max = 1.0

    epochs = 1000
    n_interior = 4096
    n_terminal = 2048

    lambda_pde = 1.0
    lambda_terminal = 50.0

    base_model = MLP(
        MLPConfig(
            input_dim=2,
            output_dim=1,
            hidden_dim=96,
            num_hidden_layers=4,
            activation="tanh",
        )
    ).to(device)

    model = ScaledPINN(
        base_model=base_model,
        strike=strike,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    mse = nn.MSELoss()

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()

        interior_spot, interior_tau = sample_interior_points(
            n_samples=n_interior,
            spot_min=spot_min,
            spot_max=spot_max,
            tau_min=tau_min,
            tau_max=tau_max,
            device=device,
        )

        terminal_spot = sample_terminal_points(
            n_samples=n_terminal,
            spot_min=spot_min,
            spot_max=spot_max,
            device=device,
        )

        terminal_tau = torch.zeros_like(terminal_spot)

        residual = black_scholes_residual(
            model=model,
            spot=interior_spot,
            tau=interior_tau,
            strike=strike,
            rate=rate,
            volatility=volatility,
        )

        pde_loss = torch.mean(residual**2)

        terminal_prediction = model(torch.cat([terminal_spot, terminal_tau], dim=1))
        terminal_target = european_call_payoff(terminal_spot, strike)

        terminal_loss = mse(terminal_prediction, terminal_target)

        total_loss = lambda_pde * pde_loss + lambda_terminal * terminal_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        total_loss_value = float(total_loss.detach().cpu())
        pde_loss_value = float(pde_loss.detach().cpu())
        terminal_loss_value = float(terminal_loss.detach().cpu())

        if total_loss_value < best_loss:
            best_loss = total_loss_value
            torch.save(model.state_dict(), best_checkpoint_path)

        if epoch == 1 or epoch % 50 == 0:
            print(
                f"Epoch {epoch}/{epochs} - "
                f"total_loss: {total_loss_value:.8f} - "
                f"pde_loss: {pde_loss_value:.8f} - "
                f"terminal_loss: {terminal_loss_value:.8f}"
            )

    torch.save(model.state_dict(), last_checkpoint_path)

    print("\nImproved PINN training completed.")
    print(f"Best checkpoint saved to: {best_checkpoint_path}")
    print(f"Last checkpoint saved to: {last_checkpoint_path}")


if __name__ == "__main__":
    train()