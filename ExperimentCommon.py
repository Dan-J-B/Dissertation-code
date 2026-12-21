"""Shared data, training, and representation-analysis helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 15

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


@dataclass
class DataBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    """Generate source or target data with a stable regression rule."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_samples, latent_dim))
    u = rng.normal(loc=nuisance_shift, scale=1.0, size=(n_samples, nuisance_dim))

    if W_z is None:
        W_z = rng.normal(0.0, 1.0, size=(latent_dim, input_dim))
    if W_u is None:
        W_u = rng.normal(0.0, 1.0, size=(nuisance_dim, input_dim))

    x = z @ W_z + nuisance_scale * u @ W_u
    x += noise_std * rng.normal(size=(n_samples, input_dim))
    y = z[:, 0] + 0.8 * z[:, 1] - 0.4 * z[:, 2]
    y += 0.1 * rng.normal(size=n_samples)
    return x.astype(np.float32), y.astype(np.float32)


def make_data_bundle(
    n_source: int = 6000,
    n_target: int = 1200,
    source_shift: float = 0.0,
    target_shift: float = 2.5,
    seed: int = SEED,
) -> dict[str, DataBundle]:
    """Generate source and target data using the fixed mixing matrices."""
    x_source, y_source = generate_synthetic_domain(
        n_samples=n_source,
        nuisance_shift=source_shift,
        seed=seed,
        W_z=W_Z_CANDIDATE,
        W_u=W_U_CANDIDATE,
    )
    x_target, y_target = generate_synthetic_domain(
        n_samples=n_target,
        nuisance_shift=target_shift,
        nuisance_scale=-2.0,
        seed=seed + 1,
        W_z=W_Z_CANDIDATE,
        W_u=W_U_CANDIDATE,
    )

    indices = np.arange(len(x_source))
    rng = np.random.default_rng(SEED + 2)
    rng.shuffle(indices)
    train_idx = indices[: int(0.8 * len(x_source))]
    test_idx = indices[int(0.8 * len(x_source)) :]

    return {
        "source": DataBundle(
            x_train=x_source[train_idx],
            y_train=y_source[train_idx],
            x_test=x_source[test_idx],
            y_test=y_source[test_idx],
        ),
        "target": DataBundle(
            x_train=np.empty((0, x_target.shape[1]), dtype=np.float32),
            y_train=np.empty((0,), dtype=np.float32),
            x_test=x_target,
            y_test=y_target,
        ),
    }


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    x_tensor = torch.from_numpy(x.astype(np.float32))
    y_tensor = torch.from_numpy(y.reshape(-1, 1).astype(np.float32))
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    x_tensor = torch.from_numpy(x.astype(np.float32)).to(device)
    y_tensor = torch.from_numpy(y).to(device).reshape(-1, 1)
    return nn.MSELoss()(model(x_tensor), y_tensor).item()


def effective_rank_from_matrix(matrix: np.ndarray) -> float:
    """Return the entropy-based effective rank of a representation matrix."""
    if matrix.size == 0:
        return 0.0

    singular_values = np.asarray(
        np.linalg.svd(matrix, compute_uv=False),
        dtype=np.float64,
    )
    if singular_values.size == 0 or np.allclose(singular_values, 0.0):
        return 0.0

    total = float(np.sum(singular_values))
    if total <= 0.0:
        return 0.0

    probabilities = singular_values / total
    probabilities = probabilities[probabilities > 0.0]
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def pca_components(
    matrix: np.ndarray,
    variance_target: float = 0.95,
) -> np.ndarray:
    """Return orthonormal PCA directions retaining a variance fraction."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.size == 0:
        return np.empty((matrix.shape[1] if matrix.ndim == 2 else 0, 0))

    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size == 0:
        return np.empty((matrix.shape[1], 0))

    explained_variance = singular_values**2
    total_variance = float(np.sum(explained_variance))
    if total_variance <= 0.0:
        return np.empty((matrix.shape[1], 0))

    cumulative_fraction = np.cumsum(explained_variance) / total_variance
    component_count = int(
        np.searchsorted(cumulative_fraction, variance_target, side="left") + 1
    )
    component_count = min(component_count, vt.shape[0], matrix.shape[1])
    return vt[:component_count].T


def pca_subspace_metrics(
    source_matrix: np.ndarray,
    target_matrix: np.ndarray,
    variance_target: float = 0.95,
) -> Tuple[float, float]:
    """Compare source and target PCA subspaces using principal angles."""
    source_components = pca_components(source_matrix, variance_target)
    target_components = pca_components(target_matrix, variance_target)

    if source_components.shape[1] == 0 or target_components.shape[1] == 0:
        return 90.0, 0.0

    overlap = source_components.T @ target_components
    cosines = np.clip(
        np.asarray(np.linalg.svd(overlap, compute_uv=False), dtype=np.float64),
        0.0,
        1.0,
    )
    mean_principal_angle = float(np.mean(np.degrees(np.arccos(cosines))))
    normalised_mean_alignment = float(np.mean(cosines**2))
    return mean_principal_angle, normalised_mean_alignment


def ci95_from_std(values: List[float]) -> float:
    """Return the approximate 95% confidence interval half-width."""
    if not values:
        return 0.0
    standard_deviation = (
        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    )
    if len(values) <= 1:
        return 0.0
    return 1.96 * standard_deviation / np.sqrt(len(values))