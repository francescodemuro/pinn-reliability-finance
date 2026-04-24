from __future__ import annotations

from pathlib import Path

import torch

from pinn_reliability.experiments.runner import (
    BlackScholesExperimentConfig,
    build_black_scholes_grid,
    compute_pricing_errors,
    run_black_scholes_reliability_experiment,
)
from pinn_reliability.models.mlp import MLP, MLPConfig
from pinn_reliability.plots.visualization import (
    save_error_heatmap,
    save_residual_heatmap,
    save_reliability_bar_chart,
)


class ScaledPINN(torch.nn.Module):
    """
    Wrapper used for the improved PINN.

    The internal network receives normalized inputs:
        (S / K, tau)

    and outputs a normalized price, which is then rescaled by K.
    """

    def __init__(self, base_model: torch.nn.Module, strike: float) -> None:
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


def build_model(model_name: str, device: str) -> torch.nn.Module:
    """
    Build the correct model architecture for each checkpoint.
    """
    if model_name == "baseline":
        model = MLP(
            MLPConfig(
                input_dim=2,
                output_dim=1,
                hidden_dim=64,
                num_hidden_layers=4,
                activation="tanh",
            )
        ).to(device)

        return model

    if model_name == "improved":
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
            strike=100.0,
        ).to(device)

        return model

    raise ValueError(f"Unknown model_name: {model_name}")


def run_analysis(
    checkpoint_path: str,
    model_name: str,
    device: str,
) -> None:
    """
    Run reliability analysis for one checkpoint and save model-specific figures.
    """
    output_dir = Path("outputs/figures/reliability")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = BlackScholesExperimentConfig(device=device)

    checkpoint = Path(checkpoint_path)

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. "
            "Run the training script first."
        )

    model = build_model(model_name=model_name, device=device)

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    print("\n" + "=" * 80)
    print(f"Running reliability analysis for: {model_name.upper()}")
    print(f"Loaded checkpoint from: {checkpoint}")
    print("=" * 80)

    result = run_black_scholes_reliability_experiment(
        model=model,
        config=config,
    )

    print("\nPricing errors against analytical Black--Scholes:")
    print(f"MAE       = {result.mae:.8f}")
    print(f"RMSE      = {result.rmse:.8f}")
    print(f"Max error = {result.max_error:.8f}")

    print("\nA posteriori reliability diagnostics:")
    print(f"PDE mean absolute residual = {result.reliability.pde_mean_abs:.8f}")
    print(f"PDE residual variance      = {result.reliability.pde_variance:.8f}")
    print(f"Terminal error             = {result.reliability.terminal_error:.8f}")
    print(f"Delta violation            = {result.reliability.delta_violation:.8f}")
    print(f"Gamma violation            = {result.reliability.gamma_violation:.8f}")
    print(f"Greek instability          = {result.reliability.greek_instability:.8f}")
    print(f"Reliability score          = {result.reliability.reliability_score:.8f}")

    spot, tau = build_black_scholes_grid(config)

    absolute_errors, _, _ = compute_pricing_errors(
        model=model,
        spot=spot,
        tau=tau,
        config=config,
    )

    save_error_heatmap(
        absolute_errors=absolute_errors,
        config=config,
        save_path=str(output_dir / f"{model_name}_error_heatmap.png"),
    )

    save_residual_heatmap(
        model=model,
        spot=spot,
        tau=tau,
        config=config,
        save_path=str(output_dir / f"{model_name}_residual_heatmap.png"),
    )

    diagnostics = {
        "PDE mean abs": result.reliability.pde_mean_abs,
        "PDE variance": result.reliability.pde_variance,
        "Terminal error": result.reliability.terminal_error,
        "Delta violation": result.reliability.delta_violation,
        "Gamma violation": result.reliability.gamma_violation,
        "Greek instability": result.reliability.greek_instability,
    }

    save_reliability_bar_chart(
        diagnostics=diagnostics,
        save_path=str(output_dir / f"{model_name}_reliability_components.png"),
    )

    print("\nFigures saved with prefix:")
    print(output_dir / f"{model_name}_*.png")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    run_analysis(
        checkpoint_path="outputs/checkpoints/bs_pinn_baseline_best.pt",
        model_name="baseline",
        device=device,
    )

    run_analysis(
        checkpoint_path="outputs/checkpoints/bs_pinn_improved_best.pt",
        model_name="improved",
        device=device,
    )


if __name__ == "__main__":
    main()