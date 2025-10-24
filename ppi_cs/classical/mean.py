from typing import Any, Tuple, Union

import numpy as np

from ..acs import _mean_acs
from ..priors import Prior


def classical_mean_acs(
    Y: np.ndarray,  # [n]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    return_aux: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray]]]:
    estimates, (estimate_stds,) = classical_mean_pointestimate(Y, return_aux=True)

    acs = _mean_acs(
        estimates,
        stds=estimate_stds,
        prior=prior,
        alpha=alpha,
        prior_scale=prior_scale,
        **prior_kwargs,
    )

    if return_aux:
        return acs, (estimates,)
    return acs


def classical_mean_pointestimate(
    Y: np.ndarray,  # [n]
    *,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray]]]:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    estimates = np.cumsum(Y) / ns  # [n]

    if return_aux:
        estimate_vars = np.cumsum(np.square(Y)) - np.square(estimates) * ns
        estimate_vars[1:] /= ns[1:] - 1
        estimate_vars[0] = estimate_vars[1]  # NOTE: arbitrary
        estimate_stds = np.sqrt(estimate_vars)  # [n]

        return estimates, (estimate_stds,)
    return estimates
