"""Row-wise chord lengths with the same dot product as the scalar norm."""

import numpy as np


def row_norm(x: np.ndarray) -> np.ndarray:
    # Match np.linalg.norm(x[i]) for 3-vectors, including float32 rounding.
    # An axis-wise sum of squares can round differently at a tree split.
    return np.sqrt((x[:, None, :] @ x[:, :, None])[:, 0, 0])


def chord_rows(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    norms = row_norm(a[..., :3] - b[..., :3])
    # Scalar promotion of a float32 norm differs in NumPy 1.x and 2.x.
    return norms.astype(np.result_type(radius * norms.dtype.type(1)), copy=False) * radius
