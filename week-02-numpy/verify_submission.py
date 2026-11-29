"""
Week 2 Automated Submission Verification Suite
Student USN: 01FE26BCS027
"""

import numpy as np
from src.task1_benchmark import usn_to_seed, run_benchmark
from src.task2_pairwise_distance import pairwise_euclidean_broadcast, pairwise_euclidean_reference
from src.task3_sobel_filter import generate_synthetic_grayscale, sobel_filter_2d_slicing, sobel_reference_loop
from src.task4_ols_regression import fit_ols_normal_equation, predict_ols


def verify_all() -> None:
    usn = "01FE26BCS027"
    seed = usn_to_seed(usn)
    assert seed == 2805953686, f"Unexpected USN seed: {seed}"

    # 1. Task 1: Vectorized Euclidean distance benchmark
    bench = run_benchmark(n_elements=1_000_000, repeats=3)
    assert bench["speedup"] > 1.0, "NumPy should outperform pure Python loop"

    # 2. Task 2: Pairwise Euclidean distance via broadcasting
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]], dtype=np.float64)
    d_bcast = pairwise_euclidean_broadcast(pts)
    d_ref = pairwise_euclidean_reference(pts)
    assert d_bcast.shape == (3, 3)
    assert np.allclose(d_bcast, [[0.0, 5.0, 10.0], [5.0, 0.0, 5.0], [10.0, 5.0, 0.0]])
    assert np.allclose(d_bcast, d_ref)

    # 3. Task 3: 3x3 Sobel edge detection via 2D slicing
    img = generate_synthetic_grayscale(size=64, seed=seed)
    _, _, mag_slice = sobel_filter_2d_slicing(img)
    mag_loop = sobel_reference_loop(img)
    assert mag_slice.shape == (62, 62)
    assert np.allclose(mag_slice, mag_loop)

    # 4. Task 4: OLS regression weights via Normal Equation
    X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]], dtype=np.float64)
    y = np.array([3.0, 5.0, 7.0, 9.0], dtype=np.float64)  # exact y = 1 + 2x
    theta = fit_ols_normal_equation(X, y)
    assert np.allclose(theta, [1.0, 2.0])
    assert np.allclose(predict_ols(X, theta), y)

    print("\nALL WEEK 2 VERIFICATION CHECKS PASSED FOR USN 01FE26BCS027!")


if __name__ == "__main__":
    verify_all()
