"""Synthetic transfer-learning experiment with a layer width bottleneck sweep.

Trains a lightweight MLP on synthetic source data and evaluates the
same model on a shifted target domain while varying the width of a bottleneck
layer. 

The data-generating mechanism is intentionally simple for this early test:
- there is a latent invariant factor z that controls the label
- there is a nuisance factor u that varies across domains
- the label depends only on the invariant factor, not on the nuisance factor
- target data shifts the nuisance distribution, promoting transfer-learning risk
- the invariant factor remains the same across domains to facilitate transfer learning capability
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from statistics import mean
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 15

# Fixed example Gaussian mixing matrices: every entry is an independent draw
# from N(0, 1). Source and target share these matrices in every seed run.
W_Z_CANDIDATE = np.array([
    [0.821503, 0.763899, -2.083493, 0.893790, -0.138612, -0.727391, 0.351965, 0.087591, -1.029088, -0.114616, 1.642247, -0.025450, 0.721044, -1.280235, -1.120749, -0.706970, 1.675290, -1.092968, -0.218086, -1.936179],
    [-0.152511, -0.139751, 0.323698, 0.217937, -1.130325, -0.155792, -0.936439, 1.483194, 1.807499, -0.557737, 0.519693, 1.775846, -0.257726, 1.582483, 0.535463, -0.062514, 2.399431, 0.404315, -0.571618, 0.364347],
    [-0.852602, -0.104631, 0.181337, 0.291579, 0.655858, 2.207983, 1.696060, -1.932130, 0.734559, -0.219323, 0.953208, 0.087983, -0.339740, -1.790429, -0.602808, -0.426725, -0.575112, -0.002727, 0.768660, 0.760544],
    [-0.290597, -0.569691, -0.402014, 0.174829, 1.094528, -0.276025, -0.586942, 1.181102, -0.394569, -1.827530, -1.214491, 0.744381, -0.176840, 1.649268, -0.147103, 0.336725, -0.230843, 0.171604, -2.280039, 0.787715],
    [-1.377450, 0.883460, 0.947361, -0.476205, 1.751938, 0.339849, 1.118843, 0.019764, -1.145048, 0.130976, 0.850189, 0.218413, -0.562510, -1.458701, -2.523461, -0.792221, -0.672587, 0.937667, 1.839558, -0.161348],
    [1.131270, 0.012200, 2.254553, 0.610251, 1.504084, -1.835449, 0.464513, 0.055418, 0.274979, 1.245413, -1.046399, -2.669072, -0.902800, 0.628205, -0.740461, -1.500049, -0.929746, -2.115106, 0.599923, 0.107556],
    [-1.218477, 0.620919, -1.663997, 0.826215, -2.191305, -0.385371, -0.416374, 0.293348, -0.507472, 0.583203, -1.181253, 0.255584, -1.777853, -0.904454, 0.559894, 0.736566, -0.318469, 0.698637, -1.227243, 0.848338],
    [0.733074, -0.817595, -0.136287, -0.239638, -0.360573, 1.192961, 0.470507, 1.410279, -0.635732, -1.820904, 0.004514, 0.619292, 1.503759, 0.625060, -2.047000, 0.375863, -0.031271, 0.109096, 1.201065, 0.243783],
], dtype=np.float32)

W_U_CANDIDATE = np.array([
    [-0.043513, 0.488964, -0.603135, -0.052523, 0.678693, -0.610635, -0.703971, -1.236920, 0.268238, 0.639252, 0.794279, 0.206287, -0.285967, -1.256363, 1.020286, 2.386884, 0.296220, -0.934451, -0.910341, 0.555560],
    [-0.766232, 0.455304, -0.450662, 0.721160, 0.290618, -1.293788, 0.748699, 0.358364, -3.421058, -0.956168, -0.807648, -0.016847, -0.712441, -0.316440, -0.623561, 0.992949, 1.803763, -0.289695, 0.177683, -0.864898],
    [1.276350, -0.652966, 0.845175, 0.916553, -0.979694, -0.521718, -1.145381, 0.767717, 0.364016, -0.851958, 3.269805, -0.376231, 1.470478, 0.167777, -0.872484, -1.619891, -0.180332, -0.498311, 0.479858, 0.768878],
    [-1.019000, -0.776976, -0.348960, 0.149159, -0.564921, -1.278178, 1.286975, 0.727536, 0.053892, 0.276097, 0.013631, 0.180028, -0.486575, 1.055848, 2.228749, -0.279145, -2.075515, 1.381328, 0.993544, 0.658567],
    [0.121957, 0.874614, 0.546807, 0.089288, -1.746035, -1.153973, -0.458537, 0.160099, 0.344256, 0.866938, 0.288576, 0.105624, 0.723404, -1.389731, -0.375988, -1.563574, 0.840137, 0.290962, -0.535401, 0.626198],
    [-0.832162, -0.914311, 1.163686, -0.726751, -0.367147, 1.102768, -0.502844, -0.104524, -2.658671, 0.568640, -1.429589, -0.772194, -0.388132, 1.314917, -0.143238, -0.349536, 1.546986, -0.253454, 0.077176, -0.036163],
    [0.210690, -1.419336, -1.070844, -0.989628, -0.398510, -0.848762, -0.486216, -0.785044, -1.014379, -1.230495, 1.058497, -1.855338, -2.322958, 0.643383, -1.251612, -1.577911, 0.810056, -0.373335, -0.660775, -0.819822],
    [0.002423, -0.897081, 0.243844, 0.369191, -1.100936, -0.271836, 0.465821, 1.702968, -0.248940, 0.156933, 2.261208, -0.425081, -0.149580, -0.429612, -0.843189, 1.066366, -0.389278, 0.926394, -0.560788, 0.576517],
    [-0.136540, 0.461738, 0.741968, 1.284689, -2.438941, 0.290537, -1.017041, 1.002764, 0.323069, 0.098673, 1.006548, 0.713646, 1.569277, -1.134148, -0.207349, 0.108121, -1.074555, 0.087245, -1.534215, 0.918977],
    [0.657313, -0.091998, 0.949120, 0.090643, -1.237689, -2.045137, 0.795739, 0.415602, 0.059262, 1.218113, -0.079511, 0.277782, 0.297053, -0.214320, 0.318947, 0.160679, -0.382491, 0.688252, -1.021145, 1.661943],
    [-0.311664, -0.887484, 0.055714, -0.993410, 0.253606, -0.002025, 0.003744, -0.500612, -0.722494, -0.103064, -0.564450, -0.136916, 1.133726, 0.005368, 2.311684, 0.748612, 0.882889, 0.822378, 0.434734, -0.810931],
    [0.848024, 1.295563, 0.701939, 0.236171, -0.752430, 2.149835, 1.378191, 0.384250, -0.547792, -1.259657, -0.923404, -0.749944, 0.454955, 0.755777, -2.079426, -0.064143, 1.544379, 1.022768, 0.603309, 0.242961],
], dtype=np.float32)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class DataBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


class BottleneckMLP(nn.Module):
    """MLP with a tunable bottleneck layer."""

    def __init__(self, input_dim: int, hidden_dim: int, bottleneck_dim: int, output_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def bottleneck_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the activations immediately after the bottleneck layer's ReLU."""
        hidden = self.net[0](x)
        hidden = torch.relu(hidden)
        bottleneck = self.net[2](hidden)
        return self.net[3](bottleneck)


class PlainMLP(nn.Module):
    """MLP without an explicit bottleneck layer, used for weight-decay or dropout analysis."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def hidden_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the activations immediately before the output layer."""
        hidden = self.net[0](x)
        hidden = self.net[1](hidden)
        hidden = self.net[2](hidden)
        return self.net[3](hidden)


def generate_synthetic_domain(
    n_samples: int,
    latent_dim: int = 8,
    nuisance_dim: int = 12,
    input_dim: int = 20,
    nuisance_shift: float = 0.0,
    nuisance_scale: float = 2.0,
    noise_std: float = 0.1,
    seed: int = SEED,
    W_z: np.ndarray | None = None,
    W_u: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a synthetic dataset with a stable regression rule and domain shift.

    The response depends only on the invariant latent variables z; the nuisance
    variables u are a domain-specific distractor. Target data shifts u, creating
    a transfer setting.

    W_z and W_u may be supplied so source and target reuse exactly the same
    latent-to-feature and nuisance-to-feature mixing matrices.
    """
    rng = np.random.default_rng(seed)

    z = rng.normal(size=(n_samples, latent_dim))
    u = rng.normal(loc=nuisance_shift, scale=1.0, size=(n_samples, nuisance_dim))

    if W_z is None:
        W_z = rng.normal(0.0, 1.0, size=(latent_dim, input_dim))
    if W_u is None:
        W_u = rng.normal(0.0, 1.0, size=(nuisance_dim, input_dim))

    x = z @ W_z + nuisance_scale * u @ W_u + noise_std * rng.normal(size=(n_samples, input_dim))
    y = z[:, 0] + 0.8 * z[:, 1] - 0.4 * z[:, 2] + 0.1 * rng.normal(size=n_samples)

    return x.astype(np.float32), y.astype(np.float32)


def make_data_bundle(
    n_source: int = 6000,
    n_target: int = 1200,
    source_shift: float = 0.0,
    target_shift: float = 2.5,
    seed: int = SEED,
) -> Dict[str, DataBundle]:
    """Generates source and target datasets with a covariate shift on nuisance variables."""
    W_z = W_Z_CANDIDATE
    W_u = W_U_CANDIDATE

    x_source, y_source = generate_synthetic_domain(
        n_samples=n_source,
        nuisance_shift=source_shift,
        seed=seed,
        W_z=W_z,
        W_u=W_u,
    )
    x_target, y_target = generate_synthetic_domain(
        n_samples=n_target,
        nuisance_shift=target_shift,
        nuisance_scale=-2,
        seed=seed + 1,
        W_z=W_z,
        W_u=W_u,
    )

    # Split source into training and held-out test data.
    idx = np.arange(len(x_source))
    rng = np.random.default_rng(SEED + 2)
    rng.shuffle(idx)

    train_idx = idx[: int(0.8 * len(x_source))]
    test_idx = idx[int(0.8 * len(x_source)) :]

    source_train = DataBundle(
        x_train=x_source[train_idx],
        y_train=y_source[train_idx],
        x_test=x_source[test_idx],
        y_test=y_source[test_idx],
    )

    target_data = DataBundle(
        x_train=np.empty((0, x_target.shape[1]), dtype=np.float32),
        y_train=np.empty((0,), dtype=np.float32),
        x_test=x_target,
        y_test=y_target,
    )

    return {
        "source": source_train,
        "target": target_data,
    }


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    x_t = torch.from_numpy(x.astype(np.float32))
    y_t = torch.from_numpy(y.reshape(-1, 1).astype(np.float32))
    dataset = TensorDataset(x_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    bottleneck_dim: int,
    device: torch.device,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 400,
    patience: int = 25,
    weight_decay: float = 0.0,
) -> Tuple[nn.Module, Dict[str, List[float]], float, float]:
    model = BottleneckMLP(
        input_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim,
        output_dim=1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    train_loader = make_loader(x_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_train_loss = float("inf")
    best_state = None
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(x_train)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * xb.size(0)
        val_loss /= len(x_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_train_loss = train_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print(f"Early stopping at epoch {epoch + 1} due to no improvement in validation loss for {patience} epochs.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val, best_train_loss


def train_model_with_weight_decay(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    device: torch.device,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 400,
    patience: int = 25,
    weight_decay: float = 0.0,
) -> Tuple[nn.Module, Dict[str, List[float]], float, float]:
    model = PlainMLP(
        input_dim=x_train.shape[1],
        hidden_dim=hidden_dim,
        output_dim=1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    train_loader = make_loader(x_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_train_loss = float("inf")
    best_state = None
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(x_train)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * xb.size(0)
        val_loss /= len(x_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_train_loss = train_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val, best_train_loss


@torch.no_grad()
def evaluate_model(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device).unsqueeze(-1)
    pred = model(x_t)
    return nn.MSELoss()(pred, y_t).item()


def effective_rank_from_matrix(matrix: np.ndarray) -> float:
    """Effective rank from the singular-value spectrum of a representation matrix.

    This is a smooth analogue of matrix rank, using the entropy of the
    normalised singular values.
    """
    if matrix.size == 0:
        return 0.0

    s = np.linalg.svd(matrix, compute_uv=False)
    s = np.asarray(s, dtype=np.float64)
    if s.size == 0 or np.allclose(s, 0.0):
        return 0.0

    total = np.sum(s)
    if total <= 0:
        return 0.0

    p = s / total
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p))))


@torch.no_grad()
def compute_bottleneck_effective_rank(model: nn.Module, x: np.ndarray, device: torch.device) -> float:
    """Return the effective rank of the bottleneck representation on a dataset."""
    model.eval()
    x_t = torch.from_numpy(x.astype(np.float32)).to(device)

    if not isinstance(model, BottleneckMLP):
        raise TypeError("compute_bottleneck_effective_rank expects a BottleneckMLP instance.")

    bottleneck = model.bottleneck_features(x_t)
    return effective_rank_from_matrix(bottleneck.detach().cpu().numpy())


@torch.no_grad()
def compute_weight_decay_effective_rank(model: nn.Module, x: np.ndarray, device: torch.device) -> float:
    """Return the effective rank of the hidden representation under a weight-decay-only model."""
    model.eval()
    x_t = torch.from_numpy(x.astype(np.float32)).to(device)

    if not isinstance(model, PlainMLP):
        raise TypeError("compute_weight_decay_effective_rank expects a PlainMLP instance.")

    hidden = model.hidden_features(x_t)
    return effective_rank_from_matrix(hidden.detach().cpu().numpy())


def ci95_from_std(values: List[float]) -> float:
    """Approximate a 95% confidence interval half-width for the mean.

    With repeated seeds, the common small-sample approximation is to use the
    standard error of the mean: SEM = sd / sqrt(n), and then 1.96 * SEM for an
    approximate 95% CI around the average performance.
    """
    if not values:
        return 0.0
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return 1.96 * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0


def run_bottleneck_sweep(
    bottleneck_widths: List[int] | None = None,
    seeds: List[int] | None = None,
    target_shift: float = 2.5,
) -> None:
    if bottleneck_widths is None:
        bottleneck_widths = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    if seeds is None:
        seeds = [15, 21, 42, 67, 88, 99, 123, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    if not bottleneck_widths or not seeds:
        raise ValueError("At least one bottleneck width and one seed are required.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Bottleneck widths: {bottleneck_widths}")
    print(f"Seeds: {seeds}")
    print(f"Target nuisance shift: {target_shift}")

    results: List[Dict[str, float]] = []
    model: nn.Module | None = None
    source: DataBundle | None = None
    target: DataBundle | None = None

    for width in bottleneck_widths:
        per_seed_metrics: List[Dict[str, float]] = []

        for seed in seeds:
            set_seed(seed)
            bundles = make_data_bundle(seed=seed, target_shift=target_shift)
            source = bundles["source"]
            target = bundles["target"]

            model, history, val_loss, train_loss = train_model(
                x_train=source.x_train,
                y_train=source.y_train,
                x_val=source.x_test,
                y_val=source.y_test,
                hidden_dim=32,
                bottleneck_dim=width,
                device=device,
                batch_size=128,
                lr=1e-3,
                epochs=400,
                patience=25,
            )

            source_test_mse = evaluate_model(model, source.x_test, source.y_test, device)
            target_test_mse = evaluate_model(model, target.x_test, target.y_test, device)
            source_rank = compute_bottleneck_effective_rank(model, source.x_test, device)
            target_rank = compute_bottleneck_effective_rank(model, target.x_test, device)
            mean_principal_angle, normalised_mean_alignment = compute_pca_subspace_metrics(
                model, source.x_test, target.x_test, device
            )

            per_seed_metrics.append(
                {
                    "seed": seed,
                    "source_test_mse": source_test_mse,
                    "target_test_mse": target_test_mse,
                    "source_effective_rank": source_rank,
                    "target_effective_rank": target_rank,
                    "mean_principal_angle": mean_principal_angle,
                    "normalised_mean_alignment": normalised_mean_alignment,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                }
            )

        source_mse_values = [item["source_test_mse"] for item in per_seed_metrics]
        target_mse_values = [item["target_test_mse"] for item in per_seed_metrics]
        source_rank_values = [item["source_effective_rank"] for item in per_seed_metrics]
        target_rank_values = [item["target_effective_rank"] for item in per_seed_metrics]
        principal_angle_values = [item["mean_principal_angle"] for item in per_seed_metrics]
        alignment_values = [item["normalised_mean_alignment"] for item in per_seed_metrics]

        mean_source = mean(source_mse_values)
        mean_target = mean(target_mse_values)
        source_std = float(np.std(source_mse_values, ddof=1)) if len(source_mse_values) > 1 else 0.0
        target_std = float(np.std(target_mse_values, ddof=1)) if len(target_mse_values) > 1 else 0.0
        source_ci95 = ci95_from_std(source_mse_values)
        target_ci95 = ci95_from_std(target_mse_values)
        source_rank_mean = mean(source_rank_values)
        target_rank_mean = mean(target_rank_values)
        source_rank_ci95 = ci95_from_std(source_rank_values)
        target_rank_ci95 = ci95_from_std(target_rank_values)
        principal_angle_mean = mean(principal_angle_values)
        principal_angle_ci95 = ci95_from_std(principal_angle_values)
        alignment_mean = mean(alignment_values)
        alignment_ci95 = ci95_from_std(alignment_values)
        best_target = min(per_seed_metrics, key=lambda r: r["target_test_mse"])

        results.append(
            {
                "bottleneck": width,
                "source_test_mse": mean_source,
                "target_test_mse": mean_target,
                "source_std": source_std,
                "target_std": target_std,
                "source_ci95": source_ci95,
                "target_ci95": target_ci95,
                "source_effective_rank": source_rank_mean,
                "target_effective_rank": target_rank_mean,
                "source_rank_ci95": source_rank_ci95,
                "target_rank_ci95": target_rank_ci95,
                "mean_principal_angle": principal_angle_mean,
                "principal_angle_ci95": principal_angle_ci95,
                "normalised_mean_alignment": alignment_mean,
                "alignment_ci95": alignment_ci95,
                "best_seed": best_target["seed"],
                "best_target_test_mse": best_target["target_test_mse"],
            }
        )

        print(
            f"Width={width:>2} | mean_source_mse={mean_source:.4f} | mean_target_mse={mean_target:.4f} | "
            f"std_target_mse={target_std:.4f} | source_eff_rank={source_rank_mean:.2f} | target_eff_rank={target_rank_mean:.2f} | "
            f"best_seed={best_target['seed']}"
        )

    plt.figure(figsize=(8, 5))
    widths = [r["bottleneck"] for r in results]
    source_mse = [r["source_test_mse"] for r in results]
    target_mse = [r["target_test_mse"] for r in results]
    source_ci = [r["source_ci95"] for r in results]
    target_ci = [r["target_ci95"] for r in results]

    plt.errorbar(widths, source_mse, yerr=source_ci, fmt="o-", capsize=4, label="Mean source test MSE ± 95% CI")
    plt.errorbar(widths, target_mse, yerr=target_ci, fmt="s-", capsize=4, label="Mean target test MSE ± 95% CI")
    plt.xlabel("Bottleneck width")
    plt.ylabel("Test MSE")
    plt.title("Synthetic transfer-learning bottleneck sweep (mean ± 95% CI across seeds)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bottleneck_sweep.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    source_effective_rank = [r["source_effective_rank"] for r in results]
    target_effective_rank = [r["target_effective_rank"] for r in results]
    source_rank_ci = [r["source_rank_ci95"] for r in results]
    target_rank_ci = [r["target_rank_ci95"] for r in results]

    plt.errorbar(widths, source_effective_rank, yerr=source_rank_ci, fmt="o-", capsize=4, label="Source effective rank ± 95% CI")
    plt.errorbar(widths, target_effective_rank, yerr=target_rank_ci, fmt="s-", capsize=4, label="Target effective rank ± 95% CI")
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Rank 1 baseline")
    plt.xlabel("Bottleneck width")
    plt.ylabel("Effective rank")
    plt.title("Effective bottleneck rank across widths (mean ± 95% CI)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bottleneck_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    target_mse = [r["target_test_mse"] for r in results]
    target_effective_rank = [r["target_effective_rank"] for r in results]
    target_mse_ci = [r["target_ci95"] for r in results]
    target_rank_ci = [r["target_rank_ci95"] for r in results]

    plt.errorbar(
        target_effective_rank,
        target_mse,
        xerr=target_rank_ci,
        yerr=target_mse_ci,
        fmt="o-",
        capsize=4,
        linewidth=2,
    )
    for x, y, w in zip(target_effective_rank, target_mse, widths):
        plt.annotate(str(w), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)

    plt.xlabel("Target effective rank")
    plt.ylabel("Mean target test MSE")
    plt.title("Target MSE vs effective rank (mean ± 95% CI)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mse_vs_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    mean_principal_angle = [r["mean_principal_angle"] for r in results]
    normalised_mean_alignment = [r["normalised_mean_alignment"] for r in results]
    angle_ci = [r["principal_angle_ci95"] for r in results]
    alignment_ci = [r["alignment_ci95"] for r in results]

    plt.errorbar(widths, mean_principal_angle, yerr=angle_ci, fmt="o-", capsize=4,
                 label="Mean principal angle ± 95% CI")
    plt.xlabel("Bottleneck width")
    plt.ylabel("Mean principal angle (degrees)")
    plt.title("Source-target final-subspace angle across bottleneck widths")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bottleneck_pca_principal_angle.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(widths, normalised_mean_alignment, yerr=alignment_ci, fmt="o-", capsize=4,
                 label="Normalised mean alignment ± 95% CI")
    plt.xlabel("Bottleneck width")
    plt.ylabel("Normalised mean alignment")
    plt.ylim(0.0, 1.05)
    plt.title("Source-target final-subspace alignment across bottleneck widths")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bottleneck_pca_alignment.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(normalised_mean_alignment, target_mse,
                 xerr=alignment_ci, yerr=target_mse_ci,
                 fmt="o-", capsize=4, linewidth=2)
    for x, y, w in zip(normalised_mean_alignment, target_mse, widths):
        plt.annotate(str(w), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)
    plt.xlabel("Normalised mean alignment")
    plt.ylabel("Mean target test MSE")
    plt.title("Target MSE vs source-target final-subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("bottleneck_mse_vs_pca_alignment.png", dpi=200)
    plt.close()

    print("\nSummary:")
    for row in results:
        print(
            f"bottleneck={row['bottleneck']:>2} | "
            f"mean_source_test_mse={row['source_test_mse']:.4f} | "
            f"mean_target_test_mse={row['target_test_mse']:.4f} | "
            f"target_std={row['target_std']:.4f} | "
            f"source_eff_rank={row['source_effective_rank']:.2f} | "
            f"target_eff_rank={row['target_effective_rank']:.2f}"
            f" | mean_principal_angle={row['mean_principal_angle']:.2f}deg"
            f" | normalised_mean_alignment={row['normalised_mean_alignment']:.4f}"
        )

    best_target = min(results, key=lambda r: r["target_test_mse"])
    print(
        f"\nBest average target-domain performance: bottleneck={best_target['bottleneck']} with "
        f"mean_target_test_mse={best_target['target_test_mse']:.4f}"
    )


def run_weight_decay_sweep(
    weight_decay_values: List[float] | None = None,
    seeds: List[int] | None = None,
    target_shift: float = 2.5,
) -> None:
    if weight_decay_values is None:
        weight_decay_values = [1e-10, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 10.0]
    if seeds is None:
        seeds = [15, 21, 42, 67, 88, 99, 123, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    if not weight_decay_values or not seeds:
        raise ValueError("At least one weight decay value and one seed are required.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Weight decay values: {weight_decay_values}")
    print(f"Seeds: {seeds}")
    print(f"Target nuisance shift: {target_shift}")

    results: List[Dict[str, float]] = []
    model: nn.Module | None = None
    source: DataBundle | None = None
    target: DataBundle | None = None

    for weight_decay in weight_decay_values:
        per_seed_metrics: List[Dict[str, float]] = []

        for seed in seeds:
            set_seed(seed)
            bundles = make_data_bundle(seed=seed, target_shift=target_shift)
            source = bundles["source"]
            target = bundles["target"]

            model, history, val_loss, train_loss = train_model_with_weight_decay(
                x_train=source.x_train,
                y_train=source.y_train,
                x_val=source.x_test,
                y_val=source.y_test,
                hidden_dim=32,
                device=device,
                batch_size=128,
                lr=1e-3,
                epochs=400,
                patience=25,
                weight_decay=weight_decay,
            )

            source_test_mse = evaluate_model(model, source.x_test, source.y_test, device)
            target_test_mse = evaluate_model(model, target.x_test, target.y_test, device)
            source_rank = compute_weight_decay_effective_rank(model, source.x_test, device)
            target_rank = compute_weight_decay_effective_rank(model, target.x_test, device)
            mean_principal_angle, normalised_mean_alignment = compute_pca_subspace_metrics(
                model, source.x_test, target.x_test, device
            )

            per_seed_metrics.append(
                {
                    "seed": seed,
                    "source_test_mse": source_test_mse,
                    "target_test_mse": target_test_mse,
                    "source_effective_rank": source_rank,
                    "target_effective_rank": target_rank,
                    "mean_principal_angle": mean_principal_angle,
                    "normalised_mean_alignment": normalised_mean_alignment,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                }
            )

        source_mse_values = [item["source_test_mse"] for item in per_seed_metrics]
        target_mse_values = [item["target_test_mse"] for item in per_seed_metrics]
        source_rank_values = [item["source_effective_rank"] for item in per_seed_metrics]
        target_rank_values = [item["target_effective_rank"] for item in per_seed_metrics]
        principal_angle_values = [item["mean_principal_angle"] for item in per_seed_metrics]
        alignment_values = [item["normalised_mean_alignment"] for item in per_seed_metrics]

        mean_source = mean(source_mse_values)
        mean_target = mean(target_mse_values)
        source_std = float(np.std(source_mse_values, ddof=1)) if len(source_mse_values) > 1 else 0.0
        target_std = float(np.std(target_mse_values, ddof=1)) if len(target_mse_values) > 1 else 0.0
        source_ci95 = ci95_from_std(source_mse_values)
        target_ci95 = ci95_from_std(target_mse_values)
        source_rank_mean = mean(source_rank_values)
        target_rank_mean = mean(target_rank_values)
        source_rank_ci95 = ci95_from_std(source_rank_values)
        target_rank_ci95 = ci95_from_std(target_rank_values)
        principal_angle_mean = mean(principal_angle_values)
        principal_angle_ci95 = ci95_from_std(principal_angle_values)
        alignment_mean = mean(alignment_values)
        alignment_ci95 = ci95_from_std(alignment_values)
        best_target = min(per_seed_metrics, key=lambda r: r["target_test_mse"])

        results.append(
            {
                "weight_decay": weight_decay,
                "source_test_mse": mean_source,
                "target_test_mse": mean_target,
                "source_std": source_std,
                "target_std": target_std,
                "source_ci95": source_ci95,
                "target_ci95": target_ci95,
                "source_effective_rank": source_rank_mean,
                "target_effective_rank": target_rank_mean,
                "source_rank_ci95": source_rank_ci95,
                "target_rank_ci95": target_rank_ci95,
                "mean_principal_angle": principal_angle_mean,
                "principal_angle_ci95": principal_angle_ci95,
                "normalised_mean_alignment": alignment_mean,
                "alignment_ci95": alignment_ci95,
                "best_seed": best_target["seed"],
                "best_target_test_mse": best_target["target_test_mse"],
            }
        )

        print(
            f"WD={weight_decay:>8.1e} | mean_source_mse={mean_source:.4f} | mean_target_mse={mean_target:.4f} | "
            f"std_target_mse={target_std:.4f} | source_eff_rank={source_rank_mean:.2f} | target_eff_rank={target_rank_mean:.2f} | "
            f"best_seed={best_target['seed']}"
        )

    plt.figure(figsize=(8, 5))
    weight_decays = [r["weight_decay"] for r in results]
    source_mse = [r["source_test_mse"] for r in results]
    target_mse = [r["target_test_mse"] for r in results]
    source_ci = [r["source_ci95"] for r in results]
    target_ci = [r["target_ci95"] for r in results]

    plt.errorbar(weight_decays, source_mse, yerr=source_ci, fmt="o-", capsize=4, label="Mean source test MSE ± 95% CI")
    plt.errorbar(weight_decays, target_mse, yerr=target_ci, fmt="s-", capsize=4, label="Mean target test MSE ± 95% CI")
    plt.xscale("log")
    plt.xlabel("Weight decay")
    plt.ylabel("Test MSE")
    plt.title("Weight-decay regularisation sweep (mean ± 95% CI across seeds)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("weight_decay_sweep.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    source_effective_rank = [r["source_effective_rank"] for r in results]
    target_effective_rank = [r["target_effective_rank"] for r in results]
    source_rank_ci = [r["source_rank_ci95"] for r in results]
    target_rank_ci = [r["target_rank_ci95"] for r in results]

    plt.errorbar(weight_decays, source_effective_rank, yerr=source_rank_ci, fmt="o-", capsize=4, label="Source effective rank ± 95% CI")
    plt.errorbar(weight_decays, target_effective_rank, yerr=target_rank_ci, fmt="s-", capsize=4, label="Target effective rank ± 95% CI")
    plt.xscale("log")
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Rank 1 baseline")
    plt.xlabel("Weight decay")
    plt.ylabel("Effective rank")
    plt.title("Effective hidden-rank across weight decay values (mean ± 95% CI)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("weight_decay_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    target_mse = [r["target_test_mse"] for r in results]
    target_effective_rank = [r["target_effective_rank"] for r in results]
    target_mse_ci = [r["target_ci95"] for r in results]
    target_rank_ci = [r["target_rank_ci95"] for r in results]

    plt.errorbar(
        target_effective_rank,
        target_mse,
        xerr=target_rank_ci,
        yerr=target_mse_ci,
        fmt="o-",
        capsize=4,
        linewidth=2,
    )
    for x, y, wd in zip(target_effective_rank, target_mse, weight_decays):
        plt.annotate(f"{wd:.1e}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)

    plt.xlabel("Target effective rank")
    plt.ylabel("Mean target test MSE")
    plt.title("Target MSE vs effective rank (mean ± 95% CI)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("weight_decay_mse_vs_effective_rank.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    mean_principal_angle = [r["mean_principal_angle"] for r in results]
    normalised_mean_alignment = [r["normalised_mean_alignment"] for r in results]
    angle_ci = [r["principal_angle_ci95"] for r in results]
    alignment_ci = [r["alignment_ci95"] for r in results]

    plt.errorbar(weight_decays, mean_principal_angle, yerr=angle_ci, fmt="o-", capsize=4,
                 label="Mean principal angle ± 95% CI")
    plt.xscale("log")
    plt.xlabel("Weight decay")
    plt.ylabel("Mean principal angle (degrees)")
    plt.title("Source-target final-subspace angle across weight decay")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("weight_decay_pca_principal_angle.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(weight_decays, normalised_mean_alignment, yerr=alignment_ci, fmt="o-", capsize=4,
                 label="Normalised mean alignment ± 95% CI")
    plt.xscale("log")
    plt.xlabel("Weight decay")
    plt.ylabel("Normalised mean alignment")
    plt.ylim(0.0, 1.05)
    plt.title("Source-target final-subspace alignment across weight decay")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("weight_decay_pca_alignment.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(normalised_mean_alignment, target_mse,
                 xerr=alignment_ci, yerr=target_mse_ci,
                 fmt="o-", capsize=4, linewidth=2)
    for x, y, wd in zip(normalised_mean_alignment, target_mse, weight_decays):
        plt.annotate(f"{wd:.1e}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)
    plt.xlabel("Normalised mean alignment")
    plt.ylabel("Mean target test MSE")
    plt.title("Target MSE vs source-target final-subspace alignment")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("weight_decay_mse_vs_pca_alignment.png", dpi=200)
    plt.close()

    print("\nWeight decay summary:")
    for row in results:
        print(
            f"wd={row['weight_decay']:.1e} | "
            f"mean_source_test_mse={row['source_test_mse']:.4f} | "
            f"mean_target_test_mse={row['target_test_mse']:.4f} | "
            f"target_std={row['target_std']:.4f} | "
            f"source_eff_rank={row['source_effective_rank']:.2f} | "
            f"target_eff_rank={row['target_effective_rank']:.2f}"
            f" | mean_principal_angle={row['mean_principal_angle']:.2f}deg"
            f" | normalised_mean_alignment={row['normalised_mean_alignment']:.4f}"
        )

    best_target = min(results, key=lambda r: r["target_test_mse"])
    print(
        f"\nBest average target-domain performance: weight_decay={best_target['weight_decay']:.1e} with "
        f"mean_target_test_mse={best_target['target_test_mse']:.4f}"
    )


def pca_components(matrix: np.ndarray, variance_target: float = 0.95) -> np.ndarray:
    """Return orthonormal PCA component directions retaining a target variance fraction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.size == 0:
        return np.empty((matrix.shape[1] if matrix.ndim == 2 else 0, 0), dtype=np.float64)

    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size == 0:
        return np.empty((matrix.shape[1], 0), dtype=np.float64)

    explained_variance = singular_values**2
    total_variance = float(np.sum(explained_variance))
    if total_variance <= 0.0:
        return np.empty((matrix.shape[1], 0), dtype=np.float64)

    cumulative_fraction = np.cumsum(explained_variance) / total_variance
    component_count = int(np.searchsorted(cumulative_fraction, variance_target, side="left") + 1)
    component_count = min(component_count, vt.shape[0], matrix.shape[1])
    return vt[:component_count].T


def pca_subspace_metrics(source_matrix: np.ndarray, target_matrix: np.ndarray) -> Tuple[float, float]:
    """Compare PCA subspaces using principal-angle cosines.

    Returns:
      mean_principal_angle_degrees
      normalised_mean_alignment

    Normalised mean alignment is the mean squared cosine across the paired
    principal directions, so it is 1 for identical subspaces and 0 for fully
    orthogonal subspaces.
    """
    source_components = pca_components(source_matrix)
    target_components = pca_components(target_matrix)

    if source_components.shape[1] == 0 or target_components.shape[1] == 0:
        return 90.0, 0.0

    overlap = source_components.T @ target_components
    cosines = np.linalg.svd(overlap, compute_uv=False)
    cosines = np.clip(np.asarray(cosines, dtype=np.float64), 0.0, 1.0)

    mean_principal_angle = float(np.mean(np.degrees(np.arccos(cosines))))
    normalised_mean_alignment = float(np.mean(cosines**2))
    return mean_principal_angle, normalised_mean_alignment


@torch.no_grad()
def compute_pca_subspace_metrics(
    model: nn.Module,
    source_x: np.ndarray,
    target_x: np.ndarray,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute PCA subspace overlap for final-layer source and target activations."""
    model.eval()

    if isinstance(model, BottleneckMLP):
        source_tensor = model.bottleneck_features(torch.from_numpy(source_x.astype(np.float32)).to(device))
        target_tensor = model.bottleneck_features(torch.from_numpy(target_x.astype(np.float32)).to(device))
    elif isinstance(model, PlainMLP):
        source_tensor = model.hidden_features(torch.from_numpy(source_x.astype(np.float32)).to(device))
        target_tensor = model.hidden_features(torch.from_numpy(target_x.astype(np.float32)).to(device))
    else:
        raise TypeError("PCA subspace analysis requires BottleneckMLP or PlainMLP.")

    source_matrix = source_tensor.detach().cpu().numpy()
    target_matrix = target_tensor.detach().cpu().numpy()
    return pca_subspace_metrics(source_matrix, target_matrix)


if __name__ == "__main__":
    run_bottleneck_sweep()
    run_weight_decay_sweep()
