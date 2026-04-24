from __future__ import annotations

import math

import torch


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """
    Standard normal cumulative distribution function.

    Uses the relation:
        N(x) = 0.5 * (1 + erf(x / sqrt(2)))
    """
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def european_call_payoff(
    spot: torch.Tensor,
    strike: float,
) -> torch.Tensor:
    """
    European call payoff.

    Args:
        spot: Underlying price tensor.
        strike: Strike price.

    Returns:
        max(S - K, 0).
    """
    return torch.clamp(spot - strike, min=0.0)


def black_scholes_call_price(
    spot: torch.Tensor,
    strike: float,
    rate: float,
    volatility: float,
    tau: torch.Tensor,
) -> torch.Tensor:
    """
    Analytical Black--Scholes price for a European call option.

    Args:
        spot: Underlying price S.
        strike: Strike K.
        rate: Risk-free rate r.
        volatility: Volatility sigma.
        tau: Time to maturity.

    Returns:
        Black--Scholes call price.
    """
    eps = 1e-8
    tau_safe = torch.clamp(tau, min=eps)

    d1 = (
        torch.log(spot / strike)
        + (rate + 0.5 * volatility**2) * tau_safe
    ) / (volatility * torch.sqrt(tau_safe))

    d2 = d1 - volatility * torch.sqrt(tau_safe)

    price = spot * normal_cdf(d1) - strike * torch.exp(-rate * tau_safe) * normal_cdf(d2)

    payoff = european_call_payoff(spot, strike)

    return torch.where(tau <= eps, payoff, price)


def black_scholes_residual(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
    strike: float,
    rate: float,
    volatility: float,
) -> torch.Tensor:
    """
    Black--Scholes PDE residual written in time-to-maturity tau.

    Standard PDE in calendar time t:
        V_t + r S V_S + 0.5 sigma^2 S^2 V_SS - rV = 0

    Since tau = T - t, we have V_t = -V_tau.
    Therefore:
        -V_tau + r S V_S + 0.5 sigma^2 S^2 V_SS - rV = 0

    Args:
        model: Neural network approximating V(S, tau).
        spot: Underlying price tensor.
        tau: Time-to-maturity tensor.
        strike: Strike price.
        rate: Risk-free rate.
        volatility: Volatility.

    Returns:
        Residual tensor.
    """
    spot = spot.clone().detach().requires_grad_(True)
    tau = tau.clone().detach().requires_grad_(True)

    inputs = torch.cat([spot, tau], dim=1)
    value = model(inputs)

    value_s = torch.autograd.grad(
        value.sum(),
        spot,
        create_graph=True,
        retain_graph=True,
    )[0]

    value_tau = torch.autograd.grad(
        value.sum(),
        tau,
        create_graph=True,
        retain_graph=True,
    )[0]

    value_ss = torch.autograd.grad(
        value_s.sum(),
        spot,
        create_graph=True,
        retain_graph=True,
    )[0]

    residual = (
        -value_tau
        + rate * spot * value_s
        + 0.5 * volatility**2 * spot**2 * value_ss
        - rate * value
    )

    return residual


def compute_delta_gamma(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute model price, Delta and Gamma using automatic differentiation.

    Args:
        model: Neural network approximating V(S, tau).
        spot: Underlying price tensor.
        tau: Time-to-maturity tensor.

    Returns:
        price, delta, gamma.
    """
    spot = spot.clone().detach().requires_grad_(True)
    tau = tau.clone().detach().requires_grad_(True)

    inputs = torch.cat([spot, tau], dim=1)
    price = model(inputs)

    delta = torch.autograd.grad(
        price.sum(),
        spot,
        create_graph=True,
        retain_graph=True,
    )[0]

    gamma = torch.autograd.grad(
        delta.sum(),
        spot,
        create_graph=True,
        retain_graph=True,
    )[0]

    return price, delta, gamma


def terminal_condition_error(
    model: torch.nn.Module,
    spot: torch.Tensor,
    strike: float,
) -> torch.Tensor:
    """
    Terminal condition error at tau = 0.

    Args:
        model: Neural network approximating V(S, tau).
        spot: Underlying prices.
        strike: Strike price.

    Returns:
        Absolute terminal error.
    """
    tau_zero = torch.zeros_like(spot)
    predicted = model(torch.cat([spot, tau_zero], dim=1))
    payoff = european_call_payoff(spot, strike)

    return torch.abs(predicted - payoff)