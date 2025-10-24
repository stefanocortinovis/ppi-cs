from typing import Any, Optional

import numpy as np

from .priors import ImproperPrior, LocalGaussianPrior, Prior


def mean_acs(
    Y: np.ndarray,  # [n]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> np.ndarray:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    Ybars = np.cumsum(Y) / ns  # [n]
    stds = np.sqrt((np.cumsum(np.square(Y)) - np.square(Ybars) * ns) / (ns - 1))

    return _mean_acs(
        Ybars,
        stds=stds,
        prior=prior,
        alpha=alpha,
        prior_scale=prior_scale,
        **prior_kwargs,
    )


def _mean_acs(
    Ybars: np.ndarray,  # [..., n]
    *,
    stds: np.ndarray,  # [..., n]
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> np.ndarray:
    if ns is None:
        n = Ybars.shape[-1]
        ns = np.arange(1, n + 1)
    else:
        assert len(ns) == Ybars.shape[-1]

    ns_sqrt = np.sqrt(ns)

    if prior is LocalGaussianPrior:
        t2 = np.square(prior_scale)
        u = (
            stds
            / ns_sqrt
            * np.sqrt((1 + 1 / (ns * t2)) * (np.log(ns * t2 + 1) - 2 * np.log(alpha)))
        )  # [n]
    elif prior is ImproperPrior:
        u = stds / ns_sqrt * np.sqrt(np.log(ns) + 2 * np.log(prior.g_inv(alpha)))  # [n]
    else:
        u = (
            stds
            / ns_sqrt
            * np.sqrt(
                np.log(ns)
                - np.log(2 * np.pi)
                - 2 * np.log(alpha)
                - 2
                * prior.log_f_tilde(
                    Ybars / np.clip(stds, a_min=1e-6, a_max=None),
                    ns,
                    scale=prior_scale,
                    **prior_kwargs,
                )
            )
        )  # [n]
        u[stds == 0] = 0.0

    return np.stack([Ybars - u, Ybars + u], axis=-1)  # [n, 2]


def mean_multivariate_acs(
    Y: np.ndarray,  # [n, d]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
):
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    Y = Y.T  # [d, n]
    Ybars = np.cumsum(Y, axis=-1) / ns  # [d, n]

    Ybar_covs = (
        np.cumsum(np.einsum("in,jn->ijn", Y, Y, optimize=True), axis=-1)  # [d, d, n]
        - np.einsum("in,jn,n->ijn", Ybars, Ybars, ns, optimize=True)  # [d, d, n]
    )
    Ybar_covs[..., 1:] /= ns[1:] - 1
    Ybar_covs[..., 0] = Ybar_covs[..., 1]  # NOTE: arbitrary

    return _mean_acs(
        Ybars,
        covs=Ybar_covs,
        prior=prior,
        alpha=alpha,
        prior_scale=prior_scale,
        **prior_kwargs,
    )


def _mean_multivariate_acs(
    Ybars: np.ndarray,  # [d, n]
    *,
    covs: np.ndarray,  # [d, d, n]
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
):
    d = Ybars.shape[0]

    if ns is None:
        n = Ybars.shape[-1]
        ns = np.arange(1, n + 1)
    else:
        assert len(ns) == Ybars.shape[-1]

    ns_sqrt = np.sqrt(ns)
    (
        eigenvalues,  # [n, d]
        eigenvectors,  # [n, d, d]
    ) = np.linalg.eigh(covs.T + 1e-10 * np.eye(d))

    max_eigvals = np.max(eigenvalues, axis=-1)

    if prior is LocalGaussianPrior:
        t2 = np.square(prior_scale)

        radius = np.sqrt(
            max_eigvals
            * 9
            * d
            / 2
            * (1 / ns + 1 / np.square(ns * prior_scale))
            * (2 + 0.5 * np.log(1 + ns * t2) - np.log(alpha))
        )  # [n]
    elif prior is ImproperPrior:
        raise NotImplementedError
    else:
        max_eigvals_sqrt = np.sqrt(max_eigvals)  # [n]

        covs_inv_sqrt = np.einsum(
            "bmn,bnk->bmk",
            np.einsum(
                "bmn,bnk->bmk",
                eigenvectors,
                ((1.0 / np.sqrt(eigenvalues))[..., None] * np.eye(d)),
            ),
            np.transpose(eigenvectors, (0, 2, 1)),
        )  # [n, d, d]

        radius = (
            max_eigvals_sqrt
            / ns_sqrt
            * np.sqrt(
                np.clip(
                    d * (np.log(ns) - np.log(2 * np.pi))
                    - 2 * np.log(alpha)
                    - 2
                    * prior.log_f_tilde(
                        np.einsum("bmn,nb->bm", covs_inv_sqrt, Ybars),  # [n, d]
                        ns[:, None],  # [n, 1]
                        d,
                        prior_scale,
                        **prior_kwargs,
                    ),
                    a_min=1e-6,
                    a_max=None,
                )
            )
        )

    return Ybars, radius
