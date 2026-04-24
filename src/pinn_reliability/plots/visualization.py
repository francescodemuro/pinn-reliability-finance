from __future__ import annotations

from pathlib import Path

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pinn_reliability.experiments.runner import BlackScholesExperimentConfig
from pinn_reliability.pde.black_scholes import black_scholes_residual

def save_error_heatmap(
    absolute_errors: torch.Tensor,
    config: BlackScholesExperimentConfig,
    save_path: str,
) -> None:
    """
    Save heatmap of absolute pricing error over the (S, tau) domain.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    error_grid = absolute_errors.reshape(config.n_spot, config.n_tau).detach().cpu()

    plt.figure(figsize=(10, 6))
    plt.imshow(
        error_grid.T,
        origin="lower",
        aspect="auto",
        extent=[
            config.spot_min,
            config.spot_max,
            config.tau_min,
            config.tau_max,
        ],
    )
    plt.colorbar(label="Absolute pricing error")
    plt.xlabel("Underlying price S")
    plt.ylabel("Time to maturity tau")
    plt.title("Absolute Pricing Error Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_residual_heatmap(
    model: torch.nn.Module,
    spot: torch.Tensor,
    tau: torch.Tensor,
    config: BlackScholesExperimentConfig,
    save_path: str,
) -> None:
    """
    Save heatmap of absolute PDE residual over the (S, tau) domain.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    residual = black_scholes_residual(
        model=model,
        spot=spot,
        tau=tau,
        strike=config.strike,
        rate=config.rate,
        volatility=config.volatility,
    )

    residual_grid = torch.abs(residual).reshape(
        config.n_spot,
        config.n_tau,
    ).detach().cpu()

    plt.figure(figsize=(10, 6))
    plt.imshow(
        residual_grid.T,
        origin="lower",
        aspect="auto",
        extent=[
            config.spot_min,
            config.spot_max,
            config.tau_min,
            config.tau_max,
        ],
    )
    plt.colorbar(label="Absolute PDE residual")
    plt.xlabel("Underlying price S")
    plt.ylabel("Time to maturity tau")
    plt.title("Absolute PDE Residual Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_reliability_bar_chart(
    diagnostics: dict[str, float],
    save_path: str,
) -> None:
    """
    Save bar chart of reliability diagnostic components.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(diagnostics.keys())
    values = list(diagnostics.values())

    plt.figure(figsize=(12, 6))
    plt.bar(labels, values)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Diagnostic value")
    plt.title("PINN Reliability Diagnostic Components")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_loss_vs_error_scatter(
    losses: list[float],
    errors: list[float],
    save_path: str,
) -> None:
    """
    Save scatter plot comparing PINN training loss and true pricing error.

    This is useful for testing whether low training loss actually correlates
    with solution accuracy.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(losses, errors)
    plt.xlabel("Training loss")
    plt.ylabel("True pricing error")
    plt.title("Training Loss vs True Pricing Error")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_reliability_vs_error_scatter(
    reliability_scores: list[float],
    errors: list[float],
    save_path: str,
) -> None:
    """
    Save scatter plot comparing reliability indicator and true pricing error.

    The key research claim is that reliability indicators may correlate better
    with true error than raw training loss.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(reliability_scores, errors)
    plt.xlabel("Reliability indicator")
    plt.ylabel("True pricing error")
    plt.title("Reliability Indicator vs True Pricing Error")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()