from typing import Tuple, Union

import numpy as np
import scipy.stats as stats

from ..classical.mean import classical_mean_pointestimate


def classical_mean_ci(
    Y: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray]]]:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    estimates, (estimate_stds,) = classical_mean_pointestimate(Y, return_aux=True)

    u = estimate_stds / np.sqrt(ns) * stats.norm.ppf(1 - alpha / 2)  # [n]

    ci = np.stack([estimates - u, estimates + u], axis=-1)  # [n, 2]

    if return_aux:
        return ci, (estimates,)
    return ci
