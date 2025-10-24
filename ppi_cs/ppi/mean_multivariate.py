from typing import Any, Optional, Tuple

import numpy as np

from ..acs import _mean_multivariate_acs
from ..priors import Prior


def ppi_mean_multivariate_acs_split(
    Y: np.ndarray,  # [n, d]
    Yhat: np.ndarray,  # [n, d]
    Yhat_unlabeled: np.ndarray,  # [n, d]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    delta: Optional[float] = None,
    point_estimate: bool = False,
    N_infinity: bool = False,  # used for some simulations
    ns: Optional[np.ndarray] = None,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    if (not point_estimate) or (not N_infinity):
        raise NotImplementedError

    (
        estimates,
        (
            imputed_mean,  # [d]
            rectifier_means,  # [d, n]
            rectifier_covs,  # [d, d, n]
            imputed_cov,  # [d, d]
        ),
    ) = _get_aux(Y, Yhat, Yhat_unlabeled, split=True, N_infinity=N_infinity)

    if ns is not None:
        rectifier_means = rectifier_means[..., ns - 1]
        rectifier_covs = rectifier_covs[..., ns - 1]
    else:
        n = rectifier_means.shape[-1]
        ns = np.arange(1, n + 1)

    center, radius = _mean_multivariate_acs(
        rectifier_means,
        covs=rectifier_covs,
        prior=prior,
        alpha=alpha,
        ns=ns,
        prior_scale=prior_scale,
        **prior_kwargs,
    )
    center += imputed_mean[:, None]  # [d, n]

    return center, radius


def _get_aux(
    Y: np.ndarray,  # [n, d]
    Yhat: np.ndarray,  # [n, d]
    Yhat_unlabeled: np.ndarray,  # [n, d],
    *,
    split: bool = False,
    N_infinity: bool = False,  # used for some simulations
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    n, d = Y.shape
    ns = np.arange(1, n + 1)

    Y = Y.T  # [d, n]
    Yhat = Yhat.T  # [d, n]

    imputed_mean = np.mean(Yhat_unlabeled, axis=0)  # [d]
    rectifiers = Y - Yhat  # [d, n]
    rectifier_means = np.cumsum(rectifiers, axis=-1) / ns  # [d, n]
    estimates = imputed_mean[:, None] + rectifier_means  # [d, n]

    if split:
        if N_infinity:
            imputed_cov = np.zeros((d, d))  # [d, d]

            rectifier_covs = (
                np.cumsum(
                    np.einsum("in,jn->ijn", rectifiers, rectifiers, optimize=True),
                    axis=-1,
                )  # [d, d, n]
                - np.einsum(
                    "in,jn,n->ijn",
                    rectifier_means,
                    rectifier_means,
                    ns,
                    optimize=True,
                )  # [d, d, n]
            )
            rectifier_covs[..., 1:] /= ns[1:] - 1
            rectifier_covs[..., 0] = rectifier_covs[..., 1]
        else:
            imputed_cov = np.cov(Yhat_unlabeled, rowvar=False, ddof=1)  # [d, d]

            raise NotImplementedError

        return estimates, (
            imputed_mean,  # [d]
            rectifier_means,  # [d, n]
            rectifier_covs,  # [d, d, n]
            imputed_cov,  # [d, d]
        )
    else:
        raise NotImplementedError
