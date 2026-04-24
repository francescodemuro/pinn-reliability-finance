from __future__ import annotations

from dataclasses import dataclass

import torch

from pinn_reliability.pde.black_scholes import (
    black_scholes_residual,
    compute_delta_gamma,
    terminal_condition_error,
)


@dataclass(frozen=True)
class ReliabilityWeights:
    """
    Weights used to combine the different diagnostic components into one
    global reliability score.
    """

    pde_mean_abs: float = 1.0
    pde_variance: float = 1.0
    terminal_error: float = 1.0
    delta_violation: float = 1.0
    gamma_violation: float = 1.0
    greek_instability: float = 1.0


@dataclass(frozen=True)
class ReliabilityResult:
    """
    Container for all reliability diagnostics.

    Attributes:
        pde_mean_abs: Mean absolute PDE residual.
        pde_variance: Variance of the PDE residual.
        terminal_error: Mean terminal condition error.
        delta_violation: Mean violation of Delta no-arbitrage condition.
        gamma_violation: Mean violation of Gamma no-arbitrage condition.
        greek_instability: Local instability of Delta and Gamma.
        reliability_score: Weighted aggregate diagnostic score.
    """

    pde_mean_abs: float
    pde_variance: float
    terminal_error: float
    delta_violation: float
    gamma_violation: float
    greek_instability: float
    reliability_score: float


def compute_pde_diagnostics(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
    strike: float,
    rate: float,
    volatility: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute PDE residual diagnostics.

    The mean absolute residual measures the average PDE violation, while the
    variance measures how unevenly the violation is distributed across the
    domain. A low mean residual with high variance may indicate localized
    failure modes.

    Returns:
        pde_mean_abs, pde_variance.
    """
    residual = black_scholes_residual(
        model=model,
        spot=spot,
        tau=tau,
        strike=strike,
        rate=rate,
        volatility=volatility,
    )

    pde_mean_abs = torch.mean(torch.abs(residual))
    pde_variance = torch.var(residual)

    return pde_mean_abs, pde_variance


def compute_terminal_diagnostic(
    model: torch.nn.Module,
    spot_terminal: torch.Tensor,
    strike: float,
) -> torch.Tensor:
    """
    Compute the mean terminal condition error.
    """
    error = terminal_condition_error(
        model=model,
        spot=spot_terminal,
        strike=strike,
    )

    return torch.mean(error)


def compute_no_arbitrage_diagnostics(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute simple no-arbitrage diagnostics for a European call.

    For a European call under standard assumptions:
        Delta should be non-negative.
        Gamma should be non-negative.

    We penalize violations:
        max(-Delta, 0)
        max(-Gamma, 0)

    Returns:
        delta_violation, gamma_violation.
    """
    _, delta, gamma = compute_delta_gamma(
        model=model,
        spot=spot,
        tau=tau,
    )

    delta_violation = torch.mean(torch.clamp(-delta, min=0.0))
    gamma_violation = torch.mean(torch.clamp(-gamma, min=0.0))

    return delta_violation, gamma_violation


def compute_greek_instability(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
    strike: float,
    band_width: float = 0.10,
) -> torch.Tensor:
    """
    Compute local instability of Greeks near the strike.

    The at-the-money region is often the most delicate part of the domain
    because the payoff has a kink at S = K. We measure instability by computing
    the variance of Delta and Gamma inside a local band around the strike.

    Args:
        model: Neural network approximating the option price.
        spot: Underlying prices.
        tau: Time-to-maturity values.
        strike: Strike price.
        band_width: Relative width around the strike. For example, 0.10 means
            S in [0.9K, 1.1K].

    Returns:
        Greek instability score.
    """
    lower = strike * (1.0 - band_width)
    upper = strike * (1.0 + band_width)

    mask = (spot >= lower) & (spot <= upper)

    if mask.sum() < 2:
        return torch.tensor(0.0, device=spot.device)

    spot_local = spot[mask].reshape(-1, 1)
    tau_local = tau[mask].reshape(-1, 1)

    _, delta, gamma = compute_delta_gamma(
        model=model,
        spot=spot_local,
        tau=tau_local,
    )

    delta_var = torch.var(delta)
    gamma_var = torch.var(gamma)

    return delta_var + gamma_var


def aggregate_reliability_score(
    pde_mean_abs: torch.Tensor,
    pde_variance: torch.Tensor,
    terminal_error: torch.Tensor,
    delta_violation: torch.Tensor,
    gamma_violation: torch.Tensor,
    greek_instability: torch.Tensor,
    weights: ReliabilityWeights,
) -> torch.Tensor:
    """
    Aggregate all diagnostic components into a single reliability score.

    Larger values indicate lower reliability.
    """
    return (
        weights.pde_mean_abs * pde_mean_abs
        + weights.pde_variance * pde_variance
        + weights.terminal_error * terminal_error
        + weights.delta_violation * delta_violation
        + weights.gamma_violation * gamma_violation
        + weights.greek_instability * greek_instability
    )


def compute_reliability_indicators(
    model: torch.nn.Module,
    interior_spot: torch.Tensor,
    interior_tau: torch.Tensor,
    terminal_spot: torch.Tensor,
    strike: float,
    rate: float,
    volatility: float,
    weights: ReliabilityWeights | None = None,
) -> ReliabilityResult:
    """
    Compute all reliability indicators for a PINN solution.

    This is the main function used in the project. It returns both individual
    diagnostics and an aggregate reliability score.

    Args:
        model: Neural network approximating the option price.
        interior_spot: Spot values inside the PDE domain.
        interior_tau: Time-to-maturity values inside the PDE domain.
        terminal_spot: Spot values at tau = 0.
        strike: Strike price.
        rate: Risk-free rate.
        volatility: Volatility.
        weights: Optional weights for the reliability score.

    Returns:
        ReliabilityResult.
    """
    if weights is None:
        weights = ReliabilityWeights()

    pde_mean_abs, pde_variance = compute_pde_diagnostics(
        model=model,
        spot=interior_spot,
        tau=interior_tau,
        strike=strike,
        rate=rate,
        volatility=volatility,
    )

    terminal_error = compute_terminal_diagnostic(
        model=model,
        spot_terminal=terminal_spot,
        strike=strike,
    )

    delta_violation, gamma_violation = compute_no_arbitrage_diagnostics(
        model=model,
        spot=interior_spot,
        tau=interior_tau,
    )

    greek_instability = compute_greek_instability(
        model=model,
        spot=interior_spot,
        tau=interior_tau,
        strike=strike,
    )

    reliability_score = aggregate_reliability_score(
        pde_mean_abs=pde_mean_abs,
        pde_variance=pde_variance,
        terminal_error=terminal_error,
        delta_violation=delta_violation,
        gamma_violation=gamma_violation,
        greek_instability=greek_instability,
        weights=weights,
    )

    return ReliabilityResult(
        pde_mean_abs=float(pde_mean_abs.detach().cpu()),
        pde_variance=float(pde_variance.detach().cpu()),
        terminal_error=float(terminal_error.detach().cpu()),
        delta_violation=float(delta_violation.detach().cpu()),
        gamma_violation=float(gamma_violation.detach().cpu()),
        greek_instability=float(greek_instability.detach().cpu()),
        reliability_score=float(reliability_score.detach().cpu()),
    )