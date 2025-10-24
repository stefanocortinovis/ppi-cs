import numpy as np


def maybe_squeeze(x: np.ndarray, axis: float) -> np.ndarray:
    if x.shape[axis] == 1:
        return np.squeeze(x, axis=axis)
    return x


def make_grid(
    l: np.ndarray,  # [p]
    u: np.ndarray,  # [p]
    grid_size: int,
):
    p = len(l)

    k = int(round(grid_size ** (1.0 / p)))
    k = max(k, 2)

    spans = np.abs(u - l)  # [p]
    k = np.where(spans == 0, 1, k).astype(int)

    axes = [
        np.linspace(l[i], u[i], k[i]) if k[i] > 1 else np.array([l[i]])
        for i in range(p)
    ]
    coords = np.meshgrid(*axes)

    return np.stack(coords, axis=-1).reshape(-1, p)


# Inflate by k neighbors along the grid axis (default k=1)
def dilate_mask_along_grid(
    mask: np.ndarray,  # [grid_size, n]
    k: int = 1,
) -> np.ndarray:
    out = mask.copy()
    for step in range(1, k + 1):
        out[step:, :] |= mask[:-step, :]  # grow downward (toward larger grid index)
        out[:-step, :] |= mask[step:, :]  # grow upward   (toward smaller grid index)
    return out
