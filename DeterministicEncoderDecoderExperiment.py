"""Deterministic encoder-decoder experiments for controlled DVIB comparison."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import List, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from ExperimentCommon import (
    ci95_from_std,
    effective_rank_from_matrix,
    evaluate_model,
    make_data_bundle,
    make_loader,
    pca_subspace_metrics,
    set_seed,
)


SweepKind = Literal["latent_dim", "weight_decay"]


class DeterministicEncoderDecoderMLP(nn.Module):
    """Deterministic encoder-decoder with a linear latent representation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def latent_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the deterministic latent representation."""
        return self.encode(x)


@dataclass
class SeedMetrics:
    seed: int
    source_mse: float
    target_mse: float
    source_rank: float
    target_rank: float
    mean_principal_angle: float
    normalised_alignment: float
    validation_mse: float
    train_mse: float


@dataclass
class SweepResult:
    parameter: float
    source_mse: float
    target_mse: float
    source_mse_ci: float
    target_mse_ci: float
    source_rank: float
    target_rank: float
    source_rank_ci: float
    target_rank_ci: float
    mean_principal_angle: float
    principal_angle_ci: float
    normalised_alignment: float
    alignment_ci: float
    best_seed: int
    best_target_mse: float


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    latent_dim: int,
    device: torch.device,
    batch_size: int = 128,
    lr: float = 1e-4,
    epochs: int = 800,
    patience: int = 100,
    weight_decay: float = 0.0,
) -> tuple[DeterministicEncoderDecoderMLP, dict[str, list[float]], float, float]:
    """Train a deterministic encoder-decoder with validation-MSE checkpointing."""
    model = DeterministicEncoderDecoderMLP(
        input_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        output_dim=1,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6,
    )
    loss_fn = nn.MSELoss()
    train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size, shuffle=False)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_train_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(x_train)
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                validation_loss += loss_fn(model(xb), yb).item() * xb.size(0)
        validation_loss /= len(x_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(validation_loss)

        if validation_loss < best_val:
            best_val = validation_loss
            best_train_loss = train_loss
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val, best_train_loss


@torch.no_grad()
def compute_latent_effective_rank(
    model: DeterministicEncoderDecoderMLP,
    x: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    x_tensor = torch.from_numpy(x.astype(np.float32)).to(device)
    latent = model.latent_features(x_tensor)
    return effective_rank_from_matrix(latent.detach().cpu().numpy())


@torch.no_grad()
def compute_latent_pca_metrics(
    model: DeterministicEncoderDecoderMLP,
    source_x: np.ndarray,
    target_x: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    source_tensor = torch.from_numpy(source_x.astype(np.float32)).to(device)
    target_tensor = torch.from_numpy(target_x.astype(np.float32)).to(device)
    source_matrix = model.latent_features(source_tensor).detach().cpu().numpy()
    target_matrix = model.latent_features(target_tensor).detach().cpu().numpy()
    return pca_subspace_metrics(source_matrix, target_matrix)


def aggregate_seed_metrics(
    parameter: float,
    metrics: List[SeedMetrics],
) -> SweepResult:
    source_mse = [item.source_mse for item in metrics]
    target_mse = [item.target_mse for item in metrics]
    source_rank = [item.source_rank for item in metrics]
    target_rank = [item.target_rank for item in metrics]
    principal_angles = [item.mean_principal_angle for item in metrics]
    alignments = [item.normalised_alignment for item in metrics]
    best_target = min(metrics, key=lambda item: item.target_mse)

    return SweepResult(
        parameter=parameter,
        source_mse=mean(source_mse),
        target_mse=mean(target_mse),
        source_mse_ci=ci95_from_std(source_mse),
        target_mse_ci=ci95_from_std(target_mse),
        source_rank=mean(source_rank),
        target_rank=mean(target_rank),
        source_rank_ci=ci95_from_std(source_rank),
        target_rank_ci=ci95_from_std(target_rank),
        mean_principal_angle=mean(principal_angles),
        principal_angle_ci=ci95_from_std(principal_angles),
        normalised_alignment=mean(alignments),
        alignment_ci=ci95_from_std(alignments),
        best_seed=best_target.seed,
        best_target_mse=best_target.target_mse,
    )


def run_sweep(
    parameters: List[float],
    sweep_kind: SweepKind,
    seeds: List[int],
    target_shift: float,
    output_prefix: str,
    lr: float = 1e-4,
) -> List[SweepResult]:
    if not parameters or not seeds:
        raise ValueError("At least one parameter value and one seed are required.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Sweep: {sweep_kind}")
    print(f"Parameter values: {parameters}")
    print(f"Seeds: {seeds}")
    print(f"Target nuisance shift: {target_shift}")
    print(f"Learning rate: {lr}")

    results: List[SweepResult] = []
    for parameter in parameters:
        per_seed_metrics: List[SeedMetrics] = []
        latent_dim = int(parameter) if sweep_kind == "latent_dim" else 64
        weight_decay = parameter if sweep_kind == "weight_decay" else 0.0

        for seed in seeds:
            set_seed(seed)
            bundles = make_data_bundle(seed=seed, target_shift=target_shift)
            source = bundles["source"]
            target = bundles["target"]

            model, _, validation_mse, train_mse = train_model(
                x_train=source.x_train,
                y_train=source.y_train,
                x_val=source.x_test,
                y_val=source.y_test,
                hidden_dim=64,
                latent_dim=latent_dim,
                device=device,
                batch_size=128,
                lr=lr,
                epochs=800,
                patience=100,
                weight_decay=weight_decay,
            )

            source_mse = evaluate_model(model, source.x_test, source.y_test, device)
            target_mse = evaluate_model(model, target.x_test, target.y_test, device)
            source_rank = compute_latent_effective_rank(model, source.x_test, device)
            target_rank = compute_latent_effective_rank(model, target.x_test, device)
            mean_angle, alignment = compute_latent_pca_metrics(
                model,
                source.x_test,
                target.x_test,
                device,
            )

            per_seed_metrics.append(
                SeedMetrics(
                    seed=seed,
                    source_mse=source_mse,
                    target_mse=target_mse,
                    source_rank=source_rank,
                    target_rank=target_rank,
                    mean_principal_angle=mean_angle,
                    normalised_alignment=alignment,
                    validation_mse=validation_mse,
                    train_mse=train_mse,
                )
            )

        result = aggregate_seed_metrics(parameter, per_seed_metrics)
        results.append(result)
        print(
            f"{sweep_kind}={parameter:g} | "
            f"source_mse={result.source_mse:.4f} | "
            f"target_mse={result.target_mse:.4f} | "
            f"source_rank={result.source_rank:.2f} | "
            f"target_rank={result.target_rank:.2f} | "
            f"mean_principal_angle={result.mean_principal_angle:.2f}deg"
        )

    plot_sweep(results, sweep_kind, output_prefix)
    print_summary(results, sweep_kind)
    return results


def plot_sweep(
    results: List[SweepResult],
    sweep_kind: SweepKind,
    output_prefix: str,
) -> None:
    parameter_values = [result.parameter for result in results]
    source_mse = [result.source_mse for result in results]
    target_mse = [result.target_mse for result in results]
    source_mse_ci = [result.source_mse_ci for result in results]
    target_mse_ci = [result.target_mse_ci for result in results]
    source_rank = [result.source_rank for result in results]
    target_rank = [result.target_rank for result in results]
    source_rank_ci = [result.source_rank_ci for result in results]
    target_rank_ci = [result.target_rank_ci for result in results]
    principal_angles = [result.mean_principal_angle for result in results]
    angle_ci = [result.principal_angle_ci for result in results]
    alignments = [result.normalised_alignment for result in results]
    alignment_ci = [result.alignment_ci for result in results]

    parameter_label = (
        "Latent dimension" if sweep_kind == "latent_dim" else "Weight decay"
    )
    log_x = sweep_kind == "weight_decay"

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        parameter_values,
        source_mse,
        yerr=source_mse_ci,
        fmt="o-",
        capsize=4,
        label="Source MSE",
    )
    plt.errorbar(
        parameter_values,
        target_mse,
        yerr=target_mse_ci,
        fmt="s-",
        capsize=4,
        label="Target MSE",
    )
    if log_x:
        plt.xscale("log")
    plt.xlabel(parameter_label)
    plt.ylabel("Test MSE")
    plt.title(f"Deterministic encoder-decoder: {parameter_label.lower()} sweep")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_mse.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        parameter_values,
        source_rank,
        yerr=source_rank_ci,
        fmt="o-",
        capsize=4,
        label="Source effective rank",
    )
    plt.errorbar(
        parameter_values,
        target_rank,
        yerr=target_rank_ci,
        fmt="s-",
        capsize=4,
        label="Target effective rank",
    )
    if log_x:
        plt.xscale("log")
    plt.xlabel(parameter_label)
    plt.ylabel("Effective rank")
    plt.title("Deterministic latent effective rank")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        target_rank,
        target_mse,
        xerr=target_rank_ci,
        yerr=target_mse_ci,
        fmt="o-",
        capsize=4,
        linewidth=2,
    )
    for x, y, parameter in zip(target_rank, target_mse, parameter_values):
        plt.annotate(
            f"{parameter:g}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )
    plt.xlabel("Target effective rank")
    plt.ylabel("Target test MSE")
    plt.title("Target MSE vs latent effective rank")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_mse_vs_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        parameter_values,
        principal_angles,
        yerr=angle_ci,
        fmt="o-",
        capsize=4,
    )
    if log_x:
        plt.xscale("log")
    plt.xlabel(parameter_label)
    plt.ylabel("Mean principal angle (degrees)")
    plt.title("Source-target latent-subspace angle")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_principal_angle.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        parameter_values,
        alignments,
        yerr=alignment_ci,
        fmt="o-",
        capsize=4,
    )
    if log_x:
        plt.xscale("log")
    plt.xlabel(parameter_label)
    plt.ylabel("Normalised mean alignment")
    plt.ylim(0.0, 1.05)
    plt.title("Source-target latent-subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_alignment.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        alignments,
        target_mse,
        xerr=alignment_ci,
        yerr=target_mse_ci,
        fmt="o-",
        capsize=4,
        linewidth=2,
    )
    for x, y, parameter in zip(alignments, target_mse, parameter_values):
        plt.annotate(
            f"{parameter:g}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )
    plt.xlabel("Normalised mean alignment")
    plt.ylabel("Target test MSE")
    plt.title("Target MSE vs latent-subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_mse_vs_alignment.png", dpi=200)
    plt.close()


def print_summary(results: List[SweepResult], sweep_kind: SweepKind) -> None:
    print("\nSummary:")
    for result in results:
        print(
            f"{sweep_kind}={result.parameter:g} | "
            f"source_mse={result.source_mse:.4f} | "
            f"target_mse={result.target_mse:.4f} | "
            f"source_rank={result.source_rank:.2f} | "
            f"target_rank={result.target_rank:.2f} | "
            f"mean_principal_angle={result.mean_principal_angle:.2f}deg | "
            f"alignment={result.normalised_alignment:.4f}"
        )

    best = min(results, key=lambda result: result.target_mse)
    print(
        f"\nBest average target performance: {sweep_kind}="
        f"{best.parameter:g}, target_mse={best.target_mse:.4f}"
    )


def run_bottleneck_sweep(
    latent_dimensions: List[int] | None = None,
    seeds: List[int] | None = None,
    target_shift: float = 2.5,
    lr: float = 1e-4,
) -> List[SweepResult]:
    if latent_dimensions is None:
        latent_dimensions = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    if seeds is None:
        seeds = [
            15,
            21,
            42,
            67,
            88,
            99,
            123,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16384,
            32768,
        ]
    return run_sweep(
        parameters=[float(value) for value in latent_dimensions],
        sweep_kind="latent_dim",
        seeds=seeds,
        target_shift=target_shift,
        output_prefix="deterministic_bottleneck",
        lr=lr,
    )


def run_weight_decay_sweep(
    weight_decay_values: List[float] | None = None,
    seeds: List[int] | None = None,
    target_shift: float = 2.5,
    lr: float = 1e-4,
) -> List[SweepResult]:
    if weight_decay_values is None:
        weight_decay_values = [
            1e-10,
            1e-6,
            1e-5,
            1e-4,
            1e-3,
            1e-2,
            1e-1,
            0.5,
            1.0,
            10.0,
        ]
    if seeds is None:
        seeds = [
            15,
            21,
            42,
            67,
            88,
            99,
            123,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16384,
            32768,
        ]
    return run_sweep(
        parameters=weight_decay_values,
        sweep_kind="weight_decay",
        seeds=seeds,
        target_shift=target_shift,
        output_prefix="deterministic_weight_decay",
        lr=lr,
    )


if __name__ == "__main__":
    run_bottleneck_sweep()
    run_weight_decay_sweep()