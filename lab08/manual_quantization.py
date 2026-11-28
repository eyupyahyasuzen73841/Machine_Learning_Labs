
from pathlib import Path

import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


CHECKPOINT = Path("checkpoints/teacher_baseline.pt")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BIT_WIDTHS = [8, 4, 2]


def symmetric_quantization(weights, bits, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    zero_point = 0

    if per_channel:
        dimensions = tuple(range(1, weights.ndim))
        max_abs = weights.abs().amax(
            dim=dimensions,
            keepdim=True
        )
    else:
        max_abs = weights.abs().max()

    scale = max_abs / qmax

    scale = torch.where(
        scale > 0,
        scale,
        torch.ones_like(scale)
    )

    quantized = torch.round(
        weights / scale + zero_point
    )

    quantized = torch.clamp(
        quantized,
        qmin,
        qmax
    ).to(torch.int8)

    reconstructed = (
        quantized.float() - zero_point
    ) * scale

    error = weights - reconstructed

    mse = torch.mean(error ** 2).item()
    mae = torch.mean(error.abs()).item()
    max_error = error.abs().max().item()

    return {
        "quantized": quantized,
        "reconstructed": reconstructed,
        "scale": scale,
        "zero_point": zero_point,
        "qmin": qmin,
        "qmax": qmax,
        "mse": mse,
        "mae": mae,
        "max_error": max_error
    }


def main():
    print("Starting manual quantization analysis...")

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    # Select the first convolutional weight tensor.
    weight_name = next(
        name
        for name, tensor in state_dict.items()
        if isinstance(tensor, torch.Tensor)
        and tensor.ndim == 4
    )

    weights = state_dict[weight_name].float()

    print(f"\nSelected tensor: {weight_name}")
    print(f"Tensor shape: {list(weights.shape)}")
    print(f"Number of weights: {weights.numel()}")
    print(f"Minimum weight: {weights.min().item():.8f}")
    print(f"Maximum weight: {weights.max().item():.8f}")

    records = []
    quantization_examples = []
    reconstructed_weights = {}

    for bits in BIT_WIDTHS:

        for method in ["per_tensor", "per_channel"]:

            result = symmetric_quantization(
                weights,
                bits,
                per_channel=(method == "per_channel")
            )

            scale = result["scale"]

            record = {
                "weight_tensor": weight_name,
                "bit_width": bits,
                "method": method,
                "qmin": result["qmin"],
                "qmax": result["qmax"],
                "zero_point": result["zero_point"],
                "scale_min": scale.min().item(),
                "scale_max": scale.max().item(),
                "scale_mean": scale.mean().item(),
                "mse": result["mse"],
                "mae": result["mae"],
                "max_absolute_error": result["max_error"]
            }

            records.append(record)

            reconstructed_weights[(bits, method)] = (
                result["reconstructed"]
            )

            expanded_scale = scale.expand_as(weights)

            # Save individual weight examples.
            for index in range(min(20, weights.numel())):
                quantization_examples.append({
                    "bit_width": bits,
                    "method": method,
                    "weight_index": index,
                    "original_weight": weights.flatten()[index].item(),
                    "scale": expanded_scale.flatten()[index].item(),
                    "zero_point": 0,
                    "quantized_value": result["quantized"].flatten()[index].item(),
                    "reconstructed_weight": result["reconstructed"].flatten()[index].item()
                })

            print(f"\n{bits}-bit | {method}")
            print(
                f"Integer range: "
                f"[{result['qmin']}, {result['qmax']}]"
            )
            print(f"Zero point: {result['zero_point']}")
            print(f"Mean scale: {scale.mean().item():.10f}")
            print(f"MSE: {result['mse']:.12f}")
            print(f"MAE: {result['mae']:.12f}")
            print(f"Max error: {result['max_error']:.12f}")

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        RESULTS_DIR / "task1_quantization_results.csv",
        index=False
    )

    pd.DataFrame(quantization_examples).to_csv(
        RESULTS_DIR / "task1_weight_examples.csv",
        index=False
    )

    # Plot MSE comparison.
    plt.figure(figsize=(9, 6))

    for method in ["per_tensor", "per_channel"]:
        subset = results_df[
            results_df["method"] == method
        ].sort_values("bit_width")

        plt.plot(
            subset["bit_width"],
            subset["mse"],
            marker="o",
            linewidth=2,
            label=method.replace("_", " ").title()
        )

    plt.xlabel("Quantization Bit Width")
    plt.ylabel("Mean Squared Error")
    plt.title("Quantization Error vs Numerical Precision")
    plt.xticks([2, 4, 8])
    plt.yscale("log")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "task1_mse_comparison.png",
        dpi=200
    )
    plt.close()

    # Plot original and reconstructed weight distributions.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, bits in zip(axes, BIT_WIDTHS):

        ax.hist(
            weights.flatten().numpy(),
            bins=40,
            alpha=0.5,
            label="Original"
        )

        ax.hist(
            reconstructed_weights[
                (bits, "per_tensor")
            ].flatten().numpy(),
            bins=40,
            alpha=0.5,
            label="Per-tensor"
        )

        ax.hist(
            reconstructed_weights[
                (bits, "per_channel")
            ].flatten().numpy(),
            bins=40,
            alpha=0.5,
            label="Per-channel"
        )

        ax.set_title(f"{bits}-bit Quantization")
        ax.set_xlabel("Weight Value")
        ax.set_ylabel("Frequency")
        ax.legend()

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "task1_weight_distributions.png",
        dpi=200
    )
    plt.close()

    print("\nFinal Quantization Results:")

    print(
        results_df[
            [
                "bit_width",
                "method",
                "mse",
                "mae",
                "max_absolute_error"
            ]
        ].to_string(index=False)
    )

    print("\nManual quantization analysis completed successfully.")


if __name__ == "__main__":
    main()
