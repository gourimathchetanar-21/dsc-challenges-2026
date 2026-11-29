"""
Week 2 - Task 3: 3x3 Sobel Edge-Detection Filter using Pure 2D Slicing
Student USN: 01FE26BCS027
"""

import hashlib
import random
import numpy as np


def usn_to_seed(usn: str = "01FE26BCS027") -> int:
    """Derive a deterministic integer seed from student USN."""
    digest = hashlib.sha256(usn.strip().upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def generate_synthetic_grayscale(size: int = 128, seed: int = 0) -> np.ndarray:
    """
    Create a deterministic (size, size) grayscale test image containing
    sharp geometric edges (square + diagonal step) plus subtle USN-seeded noise.
    """
    rng = random.Random(seed)
    img = np.full((size, size), 20.0, dtype=np.float64)

    # Bright interior square (sharp horizontal & vertical edges)
    q1, q3 = size // 4, (3 * size) // 4
    img[q1:q3, q1:q3] = 220.0

    # Inner dark core
    c1, c2 = (3 * size) // 8, (5 * size) // 8
    img[c1:c2, c1:c2] = 60.0

    # Add small USN-seeded sensor noise
    noise = np.asarray(
        [[rng.uniform(-2.0, 2.0) for _ in range(size)] for _ in range(size)],
        dtype=np.float64,
    )
    return np.clip(img + noise, 0.0, 255.0)


def sobel_filter_2d_slicing(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a 3x3 Sobel edge-detection filter on a 2D grayscale image purely via
    2D array slicing (no Python loops).

    Sobel kernels:
        Gx = [[-1,  0, +1],      Gy = [[-1, -2, -1],
              [-2,  0, +2],            [ 0,  0,  0],
              [-1,  0, +1]]            [+1, +2, +1]]

    Returns:
        gx, gy, magnitude — each of shape (H - 2, W - 2)
    """
    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")

    # Extract the 8 shifted neighbor views via 2D slicing
    tl = image[:-2, :-2]   # top-left
    tc = image[:-2, 1:-1]  # top-center
    tr = image[:-2, 2:]    # top-right

    ml = image[1:-1, :-2]  # middle-left
    mr = image[1:-1, 2:]   # middle-right

    bl = image[2:, :-2]    # bottom-left
    bc = image[2:, 1:-1]   # bottom-center
    br = image[2:, 2:]     # bottom-right

    gx = (-1.0 * tl + 1.0 * tr) + (-2.0 * ml + 2.0 * mr) + (-1.0 * bl + 1.0 * br)
    gy = (-1.0 * tl - 2.0 * tc - 1.0 * tr) + (1.0 * bl + 2.0 * bc + 1.0 * br)
    magnitude = np.hypot(gx, gy)
    return gx, gy, magnitude


def sobel_reference_loop(image: np.ndarray) -> np.ndarray:
    """Reference nested-loop 3x3 convolution for assertion verification."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    h, w = image.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float64)
    for r in range(h - 2):
        for c in range(w - 2):
            patch = image[r : r + 3, c : c + 3]
            gx = float(np.sum(patch * kx))
            gy = float(np.sum(patch * ky))
            out[r, c] = np.hypot(gx, gy)
    return out


def run_sobel_task(size: int = 128) -> np.ndarray:
    seed = usn_to_seed("01FE26BCS027")
    img = generate_synthetic_grayscale(size=size, seed=seed)

    gx, gy, mag = sobel_filter_2d_slicing(img)
    ref_mag = sobel_reference_loop(img)

    assert mag.shape == (size - 2, size - 2)
    assert np.allclose(mag, ref_mag, rtol=1e-12, atol=1e-12)

    # Verify strong edge response along vertical boundary (col = size//4 - 1)
    edge_col = size // 4 - 1
    interior_col = size // 8
    assert np.mean(np.abs(gx[:, edge_col])) > 10.0 * np.mean(np.abs(gx[:, interior_col]))

    max_err = float(np.max(np.abs(mag - ref_mag)))
    print(f"Student USN Seed       : 01FE26BCS027 (seed={seed})")
    print(f"Input Image Shape      : {img.shape}")
    print(f"Sobel Output Shape     : {mag.shape}")
    print(f"Max Gradient Magnitude : {np.max(mag):.4f}")
    print(f"Mean Edge |Gx|         : {np.mean(np.abs(gx[:, edge_col])):.2f} vs Flat {np.mean(np.abs(gx[:, interior_col])):.2f}")
    print(f"Max Error vs Loop Conv : {max_err:.2e}")
    return mag


if __name__ == "__main__":
    run_sobel_task()
