"""
Week 2 - Task 1: Euclidean Distance Benchmark (Pure Python vs NumPy)
Student USN: 01FE26BCS027
"""

import hashlib
import math
import random
import timeit
import numpy as np


def usn_to_seed(usn: str = "01FE26BCS027") -> int:
    """Derive a deterministic integer seed from student USN."""
    digest = hashlib.sha256(usn.strip().upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def euclidean_python_loop(a: list[float], b: list[float]) -> float:
    """Compute Euclidean distance between two 1D sequences using a pure Python loop."""
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return math.sqrt(total)


def euclidean_numpy_norm(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Euclidean distance between two 1D NumPy arrays using np.linalg.norm."""
    return float(np.linalg.norm(a - b))


def run_benchmark(n_elements: int = 10_000_000, repeats: int = 5) -> dict:
    seed = usn_to_seed("01FE26BCS027")
    rng = random.Random(seed)

    list_a = [rng.random() for _ in range(n_elements)]
    list_b = [rng.random() for _ in range(n_elements)]

    arr_a = np.asarray(list_a, dtype=np.float64)
    arr_b = np.asarray(list_b, dtype=np.float64)

    # Verify mathematical equivalence
    dist_py = euclidean_python_loop(list_a, list_b)
    dist_np = euclidean_numpy_norm(arr_a, arr_b)
    assert np.isclose(dist_py, dist_np, rtol=1e-12, atol=1e-12), (
        f"Mismatch: Python={dist_py}, NumPy={dist_np}"
    )

    # Benchmark using timeit (equivalent to %timeit)
    py_times = timeit.repeat(
        lambda: euclidean_python_loop(list_a, list_b),
        number=1,
        repeat=repeats,
    )
    np_times = timeit.repeat(
        lambda: euclidean_numpy_norm(arr_a, arr_b),
        number=1,
        repeat=repeats,
    )

    best_py = min(py_times)
    best_np = min(np_times)
    speedup = best_py / best_np

    print(f"Student USN Seed  : 01FE26BCS027 (seed={seed})")
    print(f"Vector Length     : {n_elements:,} float64 elements")
    print(f"Distance (Py)     : {dist_py:.10f}")
    print(f"Distance (NumPy)  : {dist_np:.10f}")
    print(f"Pure Python Loop  : {best_py * 1000:.2f} ms (best of {repeats})")
    print(f"np.linalg.norm()  : {best_np * 1000:.2f} ms (best of {repeats})")
    print(f"Vectorized Speedup: {speedup:.2f}x faster")

    return {
        "usn": "01FE26BCS027",
        "seed": seed,
        "n_elements": n_elements,
        "distance": dist_np,
        "python_sec": best_py,
        "numpy_sec": best_np,
        "speedup": speedup,
    }


if __name__ == "__main__":
    run_benchmark()
