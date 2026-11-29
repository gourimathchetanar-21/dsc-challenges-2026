# Week 2: High-Performance Vectorized Computing with NumPy

- **Student Name:** Chetana
- **USN:** `01FE26BCS027` (Deterministic SHA-256 Seed: `2805953686`)
- **Track:** 1st-Year Growth Track

---

## Project Structure

```text
week-02-numpy/
├── src/
│   ├── task1_benchmark.py           # 10^7 Euclidean distance: Python loop vs np.linalg.norm()
│   ├── task2_pairwise_distance.py   # N x N pairwise Euclidean matrix via broadcasting
│   ├── task3_sobel_filter.py        # 3x3 Sobel edge-detection filter via 2D slicing
│   └── task4_ols_regression.py      # OLS Normal Equation using np.linalg.pinv & np.dot
├── outputs/
├── verify_submission.py             # End-to-end assertions seeded with USN 01FE26BCS027
└── README.md

---

## Summary of Results & Engineering Insights

| Task | Method / NumPy Operation | Key Metric / Verification |
| :--- | :--- | :--- |
| **1. Euclidean Benchmark ($10^7$)** | `np.linalg.norm(a - b)` vs Python `for` loop | `29.42 ms` vs `378.36 ms` (**12.86x speedup**) |
| **2. Pairwise Distance ($250 \times 5$)** | Broadcasting `coords[:, None, :] - coords[None, :, :]` | Shape `(250, 250)`, max error `3.55e-15` |
| **3. $3 \times 3$ Sobel Filter ($128 \times 128$)** | Strided 2D slicing across 8 shifted neighbor views | Output `(126, 126)`, max error `3.41e-13` |
| **4. OLS Regression ($1000 \times 4$)** | `np.dot(np.linalg.pinv(np.dot(X.T, X)), np.dot(X.T, y))` | Max weight error `0.001202`, $R^2 = 0.999989$ |

### Written Insight Callouts
1. **Why Vectorization Beats Loops:** Python loops incur per-element dynamic type checks and interpreter bytecode dispatch overhead across $10^7$ iterations, whereas `np.linalg.norm` executes contiguous C/BLAS routines directly over raw `float64` memory buffers.
2. **Zero-Copy Broadcasting vs. Memory Trade-offs:** Expanding `(N, D)` to `(N, 1, D)` and `(1, N, D)` eliminates Python loops completely via virtual stride broadcasting, though it materializes an intermediate `(N, N, D)` tensor—making it blazingly fast for moderate $N$ while highlighting why memory-aware chunking matters at massive $N$.
3. **2D Slicing for Stencil Convolutions:** Overlapping 2D array slices (`image[:-2, :-2]`, `image[1:-1, 2:]`, etc.) create zero-copy views into the underlying C-contiguous image buffer, allowing full $3 \times 3$ Sobel gradient computation without nested pixel loops.
4. **Numerical Stability with `np.linalg.pinv`:** Computing the Moore-Penrose pseudoinverse via SVD (`np.linalg.pinv`) safely handles near-singular or collinear feature columns in $X^T X$ where direct matrix inversion (`np.linalg.inv`) would fail or amplify floating-point conditioning errors.
