"""
Week 2 - Task 4: Ordinary Least Squares (OLS) Regression via Normal Equation
Student USN: 01FE26BCS027
"""

import hashlib
import random
import numpy as np


def usn_to_seed(usn: str = "01FE26BCS027") -> int:
    """Derive a deterministic integer seed from student USN."""
    digest = hashlib.sha256(usn.strip().upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def fit_ols_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute Ordinary Least Squares weights:
        theta = (X^T X)^(-1) X^T y
    from scratch using np.linalg.pinv and np.dot.
    """
    Xt = X.T
    XtX = np.dot(Xt, X)
    XtX_inv = np.linalg.pinv(XtX)
    Xty = np.dot(Xt, y)
    theta = np.dot(XtX_inv, Xty)
    return theta


def predict_ols(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Predict target values y_hat = X . theta."""
    return np.dot(X, theta)


def run_ols_task(n_samples: int = 1000, noise_std: float = 0.05) -> dict:
    seed = usn_to_seed("01FE26BCS027")
    rng = random.Random(seed)

    # True parameter vector: [bias, w1, w2, w3]
    true_theta = np.array([3.50, -2.15, 4.80, 1.25], dtype=np.float64)
    n_features = len(true_theta) - 1

    # Generate design matrix X with intercept column of 1s
    raw_features = [
        [rng.uniform(-5.0, 5.0) for _ in range(n_features)]
        for _ in range(n_samples)
    ]
    X_features = np.asarray(raw_features, dtype=np.float64)
    ones_col = np.ones((n_samples, 1), dtype=np.float64)
    X = np.hstack([ones_col, X_features])

    # Generate target vector y = X . true_theta + Gaussian noise
    noise = np.asarray([rng.gauss(0.0, noise_std) for _ in range(n_samples)], dtype=np.float64)
    y = np.dot(X, true_theta) + noise

    # Estimate weights using Normal Equation with np.linalg.pinv and np.dot
    theta_hat = fit_ols_normal_equation(X, y)
    y_pred = predict_ols(X, theta_hat)

    # Evaluate R^2 and RMSE
    residuals = y - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)

    # Verify recovered parameters match ground truth within tight tolerance
    assert theta_hat.shape == true_theta.shape
    assert np.allclose(theta_hat, true_theta, atol=0.02), (
        f"Estimated theta {theta_hat} diverged from true {true_theta}"
    )
    assert r2 > 0.999

    print(f"Student USN Seed  : 01FE26BCS027 (seed={seed})")
    print(f"Design Matrix X   : shape={X.shape}")
    print(f"True Weights      : {np.round(true_theta, 5)}")
    print(f"Estimated Weights : {np.round(theta_hat, 5)}")
    print(f"Max Weight Error  : {np.max(np.abs(theta_hat - true_theta)):.6f}")
    print(f"RMSE              : {rmse:.6f}")
    print(f"R^2 Score         : {r2:.6f}")

    return {
        "usn": "01FE26BCS027",
        "seed": seed,
        "true_theta": true_theta,
        "theta_hat": theta_hat,
        "rmse": rmse,
        "r2": r2,
    }


if __name__ == "__main__":
    run_ols_task()
