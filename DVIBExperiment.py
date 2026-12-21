"""Deep variational information bottleneck beta-sweep experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean
from typing import List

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


@dataclass
class DVIBLossComponents:
    objective: torch.Tensor
    nll: torch.Tensor
    kl: torch.Tensor
    mse: torch.Tensor


@dataclass
class TrainingResult:
    model: "DVIBMLP"
    history: dict[str, list[float]]
    best_validation_mse: float
    best_train_mse: float
    best_validation_nll: float
    best_validation_kl: float


@dataclass
class DVIBDiagnostics:
    mse: float
    nll: float
    kl: float
    posterior_variance: float
    effective_rank: float


@dataclass
class SeedMetrics:
    seed: int
    source_mse: float
    target_mse: float
    source_nll: float
    target_nll: float
    source_kl: float
    target_kl: float
    source_posterior_variance: float
    target_posterior_variance: float
    source_rank: float
    target_rank: float
    mean_principal_angle: float
    normalised_alignment: float
    validation_mse: float
    train_mse: float
    validation_nll: float
    validation_kl: float


@dataclass
class SweepResult:
    beta: float
    source_mse: float
    target_mse: float
    source_mse_ci: float
    target_mse_ci: float
    source_nll: float
    target_nll: float
    source_nll_ci: float
    target_nll_ci: float
    source_kl: float
    target_kl: float
    source_kl_ci: float
    target_kl_ci: float
    source_posterior_variance: float
    target_posterior_variance: float
    source_variance_ci: float
    target_variance_ci: float
    source_rank: float
    target_rank: float
    source_rank_ci: float
    target_rank_ci: float
    mean_principal_angle: float
    principal_angle_ci: float
    normalised_alignment: float
    alignment_ci: float
    validation_mse: float
    train_mse: float
    validation_nll: float
    validation_kl: float
    best_seed: int
    best_target_mse: float


class DVIBMLP(nn.Module):
    """Gaussian encoder and nonlinear Gaussian-likelihood decoder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        output_dim: int = 1,
        decoder_variance: float = 0.01,
    ) -> None:
        super().__init__()
        if decoder_variance <= 0.0:
            raise ValueError("decoder_variance must be positive.")

        self.latent_dim = latent_dim
        self.decoder_variance = decoder_variance
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = self.encoder(x)
        mu, log_variance = parameters.chunk(2, dim=-1)
        return mu, torch.clamp(log_variance, min=-20.0, max=20.0)

    def reparameterize(
        self,
        mu: torch.Tensor,
        log_variance: torch.Tensor,
    ) -> torch.Tensor:
        standard_noise = torch.randn_like(mu)
        return mu + torch.exp(0.5 * log_variance) * standard_noise

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the posterior-mean prediction used for evaluation."""
        mu, _ = self.encode(x)
        return self.decode(mu)

    def latent_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return posterior means for representation analysis."""
        mu, _ = self.encode(x)
        return mu

    def kl_divergence(
        self,
        mu: torch.Tensor,
        log_variance: torch.Tensor,
    ) -> torch.Tensor:
        """Return analytic KL(q(z|x) || N(0,I)) per sample."""
        variance = torch.exp(log_variance)
        per_sample = 0.5 * torch.sum(
            mu.pow(2) + variance - 1.0 - log_variance,
            dim=-1,
        )
        return per_sample.mean()

    def reconstruction_nll(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Return Gaussian negative log-likelihood with fixed variance."""
        mse = nn.functional.mse_loss(prediction, target)
        constant = 0.5 * math.log(2.0 * math.pi * self.decoder_variance)
        return constant + 0.5 * mse / self.decoder_variance

    def loss_components(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        beta: float,
    ) -> DVIBLossComponents:
        """Return sampled DVIB objective and its components."""
        mu, log_variance = self.encode(x)
        latent = self.reparameterize(mu, log_variance)
        prediction = self.decode(latent)
        mse = nn.functional.mse_loss(prediction, target)
        nll = self.reconstruction_nll(prediction, target)
        kl = self.kl_divergence(mu, log_variance)
        objective = nll + beta * kl
        return DVIBLossComponents(
            objective=objective,
            nll=nll,
            kl=kl,
            mse=mse,
        )


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    latent_dim: int,
    beta: float,
    device: torch.device,
    decoder_variance: float = 0.01,
    batch_size: int = 128,
    lr: float = 1e-4,
    epochs: int = 800,
    patience: int = 100,
) -> TrainingResult:
    """Train DVIB with validation-MSE checkpointing."""
    if beta < 0.0:
        raise ValueError("beta must be non-negative.")
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if patience <= 0:
        raise ValueError("patience must be positive.")

    model = DVIBMLP(
        input_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        output_dim=1,
        decoder_variance=decoder_variance,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6,
    )
    train_loader = make_loader(x_train, y_train, batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size, shuffle=False)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_mse": [],
        "val_mse": [],
        "train_nll": [],
        "val_nll": [],
        "train_kl": [],
        "val_kl": [],
    }
    best_validation_mse = float("inf")
    best_train_mse = float("inf")
    best_validation_nll = float("inf")
    best_validation_kl = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        running_mse = 0.0
        running_nll = 0.0
        running_kl = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            components = model.loss_components(xb, yb, beta)
            components.objective.backward()
            optimizer.step()
            batch_size_actual = xb.size(0)
            running_loss += components.objective.item() * batch_size_actual
            running_mse += components.mse.item() * batch_size_actual
            running_nll += components.nll.item() * batch_size_actual
            running_kl += components.kl.item() * batch_size_actual

        train_loss = running_loss / len(x_train)
        train_mse = running_mse / len(x_train)
        train_nll = running_nll / len(x_train)
        train_kl = running_kl / len(x_train)

        model.eval()
        validation_loss = 0.0
        validation_mse = 0.0
        validation_nll = 0.0
        validation_kl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                prediction = model(xb)
                validation_mse += nn.functional.mse_loss(
                    prediction,
                    yb,
                ).item() * xb.size(0)
                components = model.loss_components(xb, yb, beta)
                validation_loss += components.objective.item() * xb.size(0)
                validation_nll += components.nll.item() * xb.size(0)
                validation_kl += components.kl.item() * xb.size(0)

        validation_loss /= len(x_val)
        validation_mse /= len(x_val)
        validation_nll /= len(x_val)
        validation_kl /= len(x_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(validation_loss)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(validation_mse)
        history["train_nll"].append(train_nll)
        history["val_nll"].append(validation_nll)
        history["train_kl"].append(train_kl)
        history["val_kl"].append(validation_kl)

        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse
            best_train_mse = train_mse
            best_validation_nll = validation_nll
            best_validation_kl = validation_kl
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

    return TrainingResult(
        model=model,
        history=history,
        best_validation_mse=best_validation_mse,
        best_train_mse=best_train_mse,
        best_validation_nll=best_validation_nll,
        best_validation_kl=best_validation_kl,
    )


@torch.no_grad()
def compute_dvib_diagnostics(
    model: DVIBMLP,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> DVIBDiagnostics:
    """Compute posterior-mean MSE, NLL, KL, variance, and effective rank."""
    model.eval()
    x_tensor = torch.from_numpy(x.astype(np.float32)).to(device)
    y_tensor = torch.from_numpy(y).to(device).reshape(-1, 1)
    mu, log_variance = model.encode(x_tensor)
    prediction = model.decode(mu)
    mse = nn.functional.mse_loss(prediction, y_tensor).item()
    nll = model.reconstruction_nll(prediction, y_tensor).item()
    kl = model.kl_divergence(mu, log_variance).item()
    variance = torch.exp(log_variance).mean().item()
    rank = effective_rank_from_matrix(mu.detach().cpu().numpy())
    return DVIBDiagnostics(
        mse=mse,
        nll=nll,
        kl=kl,
        posterior_variance=variance,
        effective_rank=rank,
    )


@torch.no_grad()
def compute_pca_metrics(
    model: DVIBMLP,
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
    beta: float,
    metrics: List[SeedMetrics],
) -> SweepResult:
    source_mse = [item.source_mse for item in metrics]
    target_mse = [item.target_mse for item in metrics]
    source_nll = [item.source_nll for item in metrics]
    target_nll = [item.target_nll for item in metrics]
    source_kl = [item.source_kl for item in metrics]
    target_kl = [item.target_kl for item in metrics]
    source_variance = [item.source_posterior_variance for item in metrics]
    target_variance = [item.target_posterior_variance for item in metrics]
    source_rank = [item.source_rank for item in metrics]
    target_rank = [item.target_rank for item in metrics]
    principal_angles = [item.mean_principal_angle for item in metrics]
    alignments = [item.normalised_alignment for item in metrics]
    validation_mse = [item.validation_mse for item in metrics]
    train_mse = [item.train_mse for item in metrics]
    validation_nll = [item.validation_nll for item in metrics]
    validation_kl = [item.validation_kl for item in metrics]
    best_target = min(metrics, key=lambda item: item.target_mse)

    return SweepResult(
        beta=beta,
        source_mse=mean(source_mse),
        target_mse=mean(target_mse),
        source_mse_ci=ci95_from_std(source_mse),
        target_mse_ci=ci95_from_std(target_mse),
        source_nll=mean(source_nll),
        target_nll=mean(target_nll),
        source_nll_ci=ci95_from_std(source_nll),
        target_nll_ci=ci95_from_std(target_nll),
        source_kl=mean(source_kl),
        target_kl=mean(target_kl),
        source_kl_ci=ci95_from_std(source_kl),
        target_kl_ci=ci95_from_std(target_kl),
        source_posterior_variance=mean(source_variance),
        target_posterior_variance=mean(target_variance),
        source_variance_ci=ci95_from_std(source_variance),
        target_variance_ci=ci95_from_std(target_variance),
        source_rank=mean(source_rank),
        target_rank=mean(target_rank),
        source_rank_ci=ci95_from_std(source_rank),
        target_rank_ci=ci95_from_std(target_rank),
        mean_principal_angle=mean(principal_angles),
        principal_angle_ci=ci95_from_std(principal_angles),
        normalised_alignment=mean(alignments),
        alignment_ci=ci95_from_std(alignments),
        validation_mse=mean(validation_mse),
        train_mse=mean(train_mse),
        validation_nll=mean(validation_nll),
        validation_kl=mean(validation_kl),
        best_seed=best_target.seed,
        best_target_mse=best_target.target_mse,
    )


def run_beta_sweep(
    beta_values: List[float] | None = None,
    seeds: List[int] | None = None,
    target_shift: float = 2.5,
    lr: float = 1e-4,
) -> List[SweepResult]:
    """Run a fixed-latent-dimension DVIB beta sweep."""
    if beta_values is None:
        beta_values = [1e-06, 1e-05, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 5.0, 10.0, 15.0, 20.0, 100.0]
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
    if not beta_values or not seeds:
        raise ValueError("At least one beta value and one seed are required.")
    if any(beta < 0.0 for beta in beta_values):
        raise ValueError("Beta values must be non-negative.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Beta values: {beta_values}")
    print(f"Seeds: {seeds}")
    print(f"Target nuisance shift: {target_shift}")
    print(f"Learning rate: {lr}")

    results: List[SweepResult] = []
    for beta in beta_values:
        per_seed_metrics: List[SeedMetrics] = []
        for seed in seeds:
            set_seed(seed)
            bundles = make_data_bundle(seed=seed, target_shift=target_shift)
            source = bundles["source"]
            target = bundles["target"]

            training = train_model(
                x_train=source.x_train,
                y_train=source.y_train,
                x_val=source.x_test,
                y_val=source.y_test,
                hidden_dim=64,
                latent_dim=64,
                beta=beta,
                device=device,
                decoder_variance=0.01,
                batch_size=128,
                lr=lr,
                epochs=800,
                patience=100,
            )
            model = training.model

            source_diagnostics = compute_dvib_diagnostics(
                model,
                source.x_test,
                source.y_test,
                device,
            )
            target_diagnostics = compute_dvib_diagnostics(
                model,
                target.x_test,
                target.y_test,
                device,
            )
            source_mse = evaluate_model(model, source.x_test, source.y_test, device)
            target_mse = evaluate_model(model, target.x_test, target.y_test, device)
            mean_angle, alignment = compute_pca_metrics(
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
                    source_nll=source_diagnostics.nll,
                    target_nll=target_diagnostics.nll,
                    source_kl=source_diagnostics.kl,
                    target_kl=target_diagnostics.kl,
                    source_posterior_variance=source_diagnostics.posterior_variance,
                    target_posterior_variance=target_diagnostics.posterior_variance,
                    source_rank=source_diagnostics.effective_rank,
                    target_rank=target_diagnostics.effective_rank,
                    mean_principal_angle=mean_angle,
                    normalised_alignment=alignment,
                    validation_mse=training.best_validation_mse,
                    train_mse=training.best_train_mse,
                    validation_nll=training.best_validation_nll,
                    validation_kl=training.best_validation_kl,
                )
            )

        result = aggregate_seed_metrics(beta, per_seed_metrics)
        results.append(result)
        print(
            f"Beta={beta:g} | source_mse={result.source_mse:.4f} | "
            f"target_mse={result.target_mse:.4f} | "
            f"source_kl={result.source_kl:.4f} | "
            f"target_kl={result.target_kl:.4f} | "
            f"source_rank={result.source_rank:.2f} | "
            f"target_rank={result.target_rank:.2f}"
        )

    plot_beta_sweep(results)
    print_summary(results)
    return results


def plot_beta_sweep(results: List[SweepResult]) -> None:
    betas = [result.beta for result in results]
    source_mse = [result.source_mse for result in results]
    target_mse = [result.target_mse for result in results]
    source_mse_ci = [result.source_mse_ci for result in results]
    target_mse_ci = [result.target_mse_ci for result in results]
    source_rank = [result.source_rank for result in results]
    target_rank = [result.target_rank for result in results]
    source_rank_ci = [result.source_rank_ci for result in results]
    target_rank_ci = [result.target_rank_ci for result in results]
    source_kl = [result.source_kl for result in results]
    target_kl = [result.target_kl for result in results]
    source_kl_ci = [result.source_kl_ci for result in results]
    target_kl_ci = [result.target_kl_ci for result in results]
    source_variance = [result.source_posterior_variance for result in results]
    target_variance = [result.target_posterior_variance for result in results]
    source_variance_ci = [result.source_variance_ci for result in results]
    target_variance_ci = [result.target_variance_ci for result in results]
    principal_angles = [result.mean_principal_angle for result in results]
    angle_ci = [result.principal_angle_ci for result in results]
    alignments = [result.normalised_alignment for result in results]
    alignment_ci = [result.alignment_ci for result in results]

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        source_mse,
        yerr=source_mse_ci,
        fmt="o-",
        capsize=4,
        label="Source MSE",
    )
    plt.errorbar(
        betas,
        target_mse,
        yerr=target_mse_ci,
        fmt="s-",
        capsize=4,
        label="Target MSE",
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Test MSE")
    plt.title("DVIB beta sweep: source and target MSE")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("dvib_beta_mse.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        source_rank,
        yerr=source_rank_ci,
        fmt="o-",
        capsize=4,
        label="Source effective rank",
    )
    plt.errorbar(
        betas,
        target_rank,
        yerr=target_rank_ci,
        fmt="s-",
        capsize=4,
        label="Target effective rank",
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Effective rank")
    plt.title("DVIB posterior-mean effective rank")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("dvib_beta_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        source_kl,
        yerr=source_kl_ci,
        fmt="o-",
        capsize=4,
        label="Source KL",
    )
    plt.errorbar(
        betas,
        target_kl,
        yerr=target_kl_ci,
        fmt="s-",
        capsize=4,
        label="Target KL",
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Mean KL")
    plt.title("DVIB posterior KL")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("dvib_beta_kl.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        source_variance,
        yerr=source_variance_ci,
        fmt="o-",
        capsize=4,
        label="Source posterior variance",
    )
    plt.errorbar(
        betas,
        target_variance,
        yerr=target_variance_ci,
        fmt="s-",
        capsize=4,
        label="Target posterior variance",
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Mean posterior variance")
    plt.title("DVIB posterior variance")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("dvib_beta_posterior_variance.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        principal_angles,
        yerr=angle_ci,
        fmt="o-",
        capsize=4,
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Mean principal angle (degrees)")
    plt.title("DVIB source-target posterior-mean subspace angle")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("dvib_beta_principal_angle.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        betas,
        alignments,
        yerr=alignment_ci,
        fmt="o-",
        capsize=4,
    )
    plt.xscale("log")
    plt.xlabel("Beta")
    plt.ylabel("Normalised mean alignment")
    plt.ylim(0.0, 1.05)
    plt.title("DVIB source-target posterior-mean subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("dvib_beta_alignment.png", dpi=200)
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
    for x, y, beta in zip(target_rank, target_mse, betas):
        plt.annotate(
            f"{beta:g}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )
    plt.xlabel("Target effective rank")
    plt.ylabel("Target test MSE")
    plt.title("DVIB target MSE vs posterior-mean effective rank")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("dvib_mse_vs_effective_rank.png", dpi=200)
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
    for x, y, beta in zip(alignments, target_mse, betas):
        plt.annotate(
            f"{beta:g}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=9,
        )
    plt.xlabel("Normalised mean alignment")
    plt.ylabel("Target test MSE")
    plt.title("DVIB target MSE vs posterior-mean subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("dvib_mse_vs_alignment.png", dpi=200)
    plt.close()


def print_summary(results: List[SweepResult]) -> None:
    print("\nDVIB beta summary:")
    for result in results:
        print(
            f"beta={result.beta:g} | "
            f"source_mse={result.source_mse:.4f} | "
            f"target_mse={result.target_mse:.4f} | "
            f"source_kl={result.source_kl:.4f} | "
            f"target_kl={result.target_kl:.4f} | "
            f"source_rank={result.source_rank:.2f} | "
            f"target_rank={result.target_rank:.2f} | "
            f"mean_principal_angle={result.mean_principal_angle:.2f}deg | "
            f"alignment={result.normalised_alignment:.4f}"
        )

    best = min(results, key=lambda result: result.target_mse)
    print(
        f"\nBest average target performance: beta={best.beta:g}, "
        f"target_mse={best.target_mse:.4f}"
    )


if __name__ == "__main__":
    run_beta_sweep()