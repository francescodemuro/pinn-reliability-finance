from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    output_dir = Path("outputs/figures/reliability")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Results obtained from the two reliability experiments
    results = {
        "Baseline PINN": {
            "mae": 3.3571,
            "rmse": 5.9547,
            "max_error": 22.7909,
            "reliability_score": 16.3498,
        },
        "Improved PINN": {
            "mae": 0.7690,
            "rmse": 1.2736,
            "max_error": 7.1507,
            "reliability_score": 4.1759,
        },
    }

    # Save table as text
    table_path = output_dir / "baseline_vs_improved_table.txt"

    with table_path.open("w", encoding="utf-8") as f:
        f.write("Baseline vs Improved PINN\n")
        f.write("=" * 80 + "\n")
        f.write(
            f"{'Model':<20} "
            f"{'MAE':>12} "
            f"{'RMSE':>12} "
            f"{'Max Error':>12} "
            f"{'Reliability':>15}\n"
        )
        f.write("-" * 80 + "\n")

        for model_name, values in results.items():
            f.write(
                f"{model_name:<20} "
                f"{values['mae']:>12.4f} "
                f"{values['rmse']:>12.4f} "
                f"{values['max_error']:>12.4f} "
                f"{values['reliability_score']:>15.4f}\n"
            )

    # Data for plots
    model_names = list(results.keys())
    mae_values = [results[name]["mae"] for name in model_names]
    rmse_values = [results[name]["rmse"] for name in model_names]
    reliability_values = [results[name]["reliability_score"] for name in model_names]

    # Plot reliability score vs MAE
    plt.figure(figsize=(8, 6))
    plt.scatter(reliability_values, mae_values, s=120)

    for name, x, y in zip(model_names, reliability_values, mae_values):
        plt.annotate(name, (x, y), textcoords="offset points", xytext=(8, 8))

    plt.xlabel("Reliability score")
    plt.ylabel("MAE")
    plt.title("Reliability Score vs True Pricing Error (MAE)")
    plt.tight_layout()
    plt.savefig(output_dir / "reliability_vs_mae.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot reliability score vs RMSE
    plt.figure(figsize=(8, 6))
    plt.scatter(reliability_values, rmse_values, s=120)

    for name, x, y in zip(model_names, reliability_values, rmse_values):
        plt.annotate(name, (x, y), textcoords="offset points", xytext=(8, 8))

    plt.xlabel("Reliability score")
    plt.ylabel("RMSE")
    plt.title("Reliability Score vs True Pricing Error (RMSE)")
    plt.tight_layout()
    plt.savefig(output_dir / "reliability_vs_rmse.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Bar chart comparison
    x_positions = range(len(model_names))

    plt.figure(figsize=(9, 6))
    plt.bar(x_positions, reliability_values)
    plt.xticks(list(x_positions), model_names)
    plt.ylabel("Reliability score")
    plt.title("A Posteriori Reliability Score Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "reliability_score_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Comparison figures saved to:")
    print(output_dir)
    print(f"Table saved to: {table_path}")


if __name__ == "__main__":
    main()