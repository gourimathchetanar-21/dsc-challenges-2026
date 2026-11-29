"""
Week 2 - Task 2: Pairwise Euclidean Distance Matrix via Broadcasting
Student USN: 01FE26BCS027
"""

import hashlib
import math
import random
import numpy as np


def usn_to_seed(usn: str = "01FE26BCS027") -> int:
    """Derive a deterministic integer seed from student USN."""
    digest = hashlib.sha256(usn.strip().upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def pairwise_euclidean_broadcast(coords: np.ndarray) -> np.ndarray:
    """
    Compute full (N, N) pairwise Euclidean distance matrix for (N, D) coordinates
    purely using NumPy broadcasting without any loops.
    """
    # Expand (N, D) -> (N, 1, D) and (1, N, D); difference broadcasts to (N, N, D)
    diffs = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diffs ** 2, axis=-1))


def pairwise_euclidean_reference(coords: np.ndarray) -> np.ndarray:
    """Reference nested-loop implementation used strictly to verify assertions."""
    n = coords.shape[0]
    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            dist_mat[i, j] = math.sqrt(sum((coords[i, d] - coords[j, d]) ** 2 for d in range(coords.shape[1])))
    return dist_mat


def run_pairwise_task(n_points: int = 250, dims: int = 5) -> np.ndarray:
    seed = usn_to_seed("01FE26BCS027")
    rng = random.Random(seed)

    data = [[rng.uniform(-10.0, 10.0) for _ in range(dims)] for _ in range(n_points)]
    coords = np.asarray(data, dtype=np.float64)

    dist_broadcast = pairwise_euclidean_broadcast(coords)
    dist_ref = pairwise_euclidean_reference(coords)

    # Assertions for shape, symmetry, zero diagonal, and numerical accuracy
    assert dist_broadcast.shape == (n_points, n_points)
    assert np.allclose(np.diag(dist_broadcast), 0.0, atol=1e-12)
    assert np.allclose(dist_broadcast, dist_broadcast.T, rtol=1e-12, atol=1e-12)
    assert np.allclose(dist_broadcast, dist_ref, rtol=1e-12, atol=1e-12)

    max_err = float(np.max(np.abs(dist_broadcast - dist_ref)))
    print(f"Student USN Seed    : 01FE26BCS027 (seed={seed})")
    print(f"Input Coordinates   : shape={coords.shape} (N={n_points}, D={dims})")
    print(f"Output Matrix Shape : {dist_broadcast.shape}")
    print(f"Diagonal Zero Check : Passed (max diag = {np.max(np.abs(np.diag(dist_broadcast))):.2e})")
    print(f"Symmetry Check      : Passed")
    print(f"Max Error vs Loop   : {max_err:.2e}")
    print(f"Sample [0, :5]      : {np.round(dist_broadcast[0, :5], 4)}")
    return dist_broadcast


if __name__ == "__main__":
    run_pairwise_task()
