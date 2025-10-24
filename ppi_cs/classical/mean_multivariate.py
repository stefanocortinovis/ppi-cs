from typing import Any, Optional, Tuple

import numpy as np

from ..acs import _mean_multivariate_acs
from ..priors import Prior


def classical_mean_multivariate_acs(
    Y: np.ndarray,  # [n, d]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Tuple[np.ndarray, Tuple[np.ndarray]]:
    thetas, theta_covs = _get_aux(Y)

    if ns is not None:
        thetas = thetas[..., ns - 1]
        theta_covs = theta_covs[..., ns - 1]
    else:
        n = thetas.shape[-1]
        ns = np.arange(1, n + 1)

    return _mean_multivariate_acs(
        thetas,
        covs=theta_covs,
        prior=prior,
        alpha=alpha,
        ns=ns,
        prior_scale=prior_scale,
        **prior_kwargs,
    )


def _get_aux(
    Y: np.ndarray,  # [n, d]
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = Y.shape
    ns = np.arange(1, n + 1)

    Y = Y.T  # [d, n]
    thetas = np.cumsum(Y, axis=-1) / ns  # [d, n]

    theta_covs = (
        np.cumsum(
            np.einsum("in,jn->ijn", Y, Y, optimize=True),
            axis=-1,
        )  # [d, d, n]
        - np.einsum("in,jn,n->ijn", thetas, thetas, ns, optimize=True)  # [d, d, n]
    )
    theta_covs[..., 1:] /= ns[1:] - 1
    theta_covs[..., 0] = theta_covs[..., 1]  # NOTE: arbitrary

    return thetas, theta_covs
