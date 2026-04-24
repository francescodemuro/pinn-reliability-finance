from __future__ import annotations

from dataclasses import dataclass

import torch

from pinn_reliability.indicators.reliability import (
    ReliabilityResult,
    compute_reliability_indicators,
)
from pinn_reliability.pde.black_scholes import black_scholes_call_price


@dataclass(frozen=True)
class BlackScholesExperimentConfig:
    """
    Configuration for Black--Scholes reliability experiments.
    """

    strike: float = 100.0
    rate: float = 0.03
    volatility: float = 0.20
    spot_min: float = 50.0
    spot_max: float = 150.0
    tau_min: float = 0.01
    tau_max: float = 1.0
    n_spot: int = 80
    n_tau: int = 80
    device: str = "cpu"


@dataclass(frozen=True)
class ExperimentResult:
    """
    Result of a reliability experiment.

    Attributes:
        mae: Mean absolute pricing error.
        rmse: Root mean squared pricing error.
        max_error: Maximum absolute pricing error.
        reliability: A posteriori reliability diagnostics.
    """

    mae: float
    rmse: float
    max_error: float
    reliability: ReliabilityResult


def build_black_scholes_grid(
    config: BlackScholesExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build a structured grid over the Black--Scholes domain.

    Returns:
        spot_flat: Flattened spot tensor with shape (N, 1).
        tau_flat: Flattened tau tensor with shape (N, 1).
    """
    spot_values = torch.linspace(
        config.spot_min,
        config.spot_max,
        config.n_spot,
        device=config.device,
    )

    tau_values = torch.linspace(
        config.tau_min,
        config.tau_max,
        config.n_tau,
        device=config.device,
    )

    spot_grid, tau_grid = torch.meshgrid(
        spot_values,
        tau_values,
        indexing="ij",
    )

    spot_flat = spot_grid.reshape(-1, 1)
    tau_flat = tau_grid.reshape(-1, 1)

    return spot_flat, tau_flat


def compute_pricing_errors(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
    config: BlackScholesExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute pricing errors against the analytical Black--Scholes solution.

    Returns:
        absolute_errors, predicted_prices, exact_prices.
    """
    model.eval()

    with torch.no_grad():
        inputs = torch.cat([spot, tau], dim=1)
        predicted_prices = model(inputs)

        exact_prices = black_scholes_call_price(
            spot=spot,
            strike=config.strike,
            rate=config.rate,
            volatility=config.volatility,
            tau=tau,
        )

        absolute_errors = torch.abs(predicted_prices - exact_prices)

    return absolute_errors, predicted_prices, exact_prices


def summarize_errors(
    absolute_errors: torch.Tensor,
) -> tuple[float, float, float]:
    """
    Summarize pricing errors.

    Returns:
        mae, rmse, max_error.
    """
    mae = torch.mean(absolute_errors)
    rmse = torch.sqrt(torch.mean(absolute_errors**2))
    max_error = torch.max(absolute_errors)

    return (
        float(mae.detach().cpu()),
        float(rmse.detach().cpu()),
        float(max_error.detach().cpu()),
    )


def run_black_scholes_reliability_experiment(
    model: torch.nn.Module,
    config: BlackScholesExperimentConfig | None = None,
) -> ExperimentResult:
    """
    Run a full reliability analysis for a trained Black--Scholes PINN.

    The experiment compares the model against the analytical solution and
    computes reliability diagnostics that do not require ground-truth labels.

    Args:
        model: Trained PINN model.
        config: Optional experiment configuration.

    Returns:
        ExperimentResult.
    """
    if config is None:
        config = BlackScholesExperimentConfig()

    model = model.to(config.device)
    model.eval()

    spot, tau = build_black_scholes_grid(config)

    absolute_errors, _, _ = compute_pricing_errors(
        model=model,
        spot=spot,
        tau=tau,
        config=config,
    )

    mae, rmse, max_error = summarize_errors(absolute_errors)

    terminal_spot = torch.linspace(
        config.spot_min,
        config.spot_max,
        config.n_spot,
        device=config.device,
    ).reshape(-1, 1)

    reliability = compute_reliability_indicators(
        model=model,
        interior_spot=spot,
        interior_tau=tau,
        terminal_spot=terminal_spot,
        strike=config.strike,
        rate=config.rate,
        volatility=config.volatility,
    )

    return ExperimentResult(
        mae=mae,
        rmse=rmse,
        max_error=max_error,
        reliability=reliability,
    )