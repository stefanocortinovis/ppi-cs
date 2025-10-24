import logging
from typing import Any, Optional

import numpy as np
import scipy.special as sc

from ..acs import _mean_acs
from ..classical.logistic import logistic
from ..priors import ImproperPrior, LocalGaussianPrior, Prior
from ..utils import dilate_mask_along_grid, make_grid


# TODO: implement estimation
def ppi_logistic_acs(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    X_unlabeled: np.ndarray,  # [N, p]
    Yhat_unlabeled: np.ndarray,  # [N],
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    grid_center: Optional[np.ndarray] = None,  # [grid_size, p]
    grid_size: int = 1000,
    grid_relative: bool = False,
    grid_radius: float = 1.0,
    max_refinements: int = 10,
    dilate_k: Optional[int] = None,
    verbose: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
):
    if prior not in (ImproperPrior, LocalGaussianPrior):
        raise ValueError(
            f"Prior {prior} not supported. "
            "Only improper priors are supported by joint PPI."
        )

    n = X.shape[0]

    if ns is None:
        n = Y.shape[-1]
        ns = np.arange(1, n + 1)
        assert grid_center is not None
    else:
        assert np.all(ns[:-1] < ns[1:])  # ns must be sorted

        ns_min = ns[0]

        if grid_center is None:
            grid_center = logistic(X[: ns_min - 1], Y[: ns_min - 1])[None, :]  # [1, p]

        ns_max = ns[-1]
        X = X[:ns_max]
        Y = Y[:ns_max]
        Yhat = Yhat[:ns_max]

    if grid_relative:
        grid_radius = grid_radius * np.clip(grid_center, a_min=1e-6, a_max=None)

    ns_u = ns.copy()
    grid_radius_u = np.copy(grid_radius)
    num_refinements = 0

    while len(ns_u) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_u refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_u = grid_center + grid_radius_u  # [1, p]

        ns_u_max = ns_u[-1]

        g_means, g_stds = _get_aux(
            X[:ns_u_max],
            Y[:ns_u_max],
            Yhat[:ns_u_max],
            X_unlabeled,
            Yhat_unlabeled,
            grid=grid_u,
            split=False,
        )

        cs_g = _mean_acs(
            g_means[..., ns_u - 1],
            stds=g_stds[..., ns_u - 1],
            prior=prior,
            alpha=alpha,
            prior_scale=prior_scale,
            ns=ns_u,
            **prior_kwargs,
        )

        in_region = np.logical_and(cs_g[..., 0] < 0, cs_g[..., 1] > 0)
        in_region = np.all(in_region, axis=-2)

        ns_u = ns_u[in_region[0]]

        grid_radius_u *= 2
        num_refinements += 1

    ns_l = ns.copy()
    grid_radius_l = np.copy(grid_radius)
    num_refinements = 0

    while len(ns_l) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_u refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_l = grid_center - grid_radius_l  # [1, p]

        ns_l_max = ns_l[-1]

        g_means, g_stds = _get_aux(
            X[:ns_l_max],
            Y[:ns_l_max],
            Yhat[:ns_l_max],
            X_unlabeled,
            Yhat_unlabeled,
            grid=grid_l,
            split=False,
        )

        cs_g = _mean_acs(
            g_means[..., ns_l - 1],
            stds=g_stds[..., ns_l - 1],
            prior=prior,
            alpha=alpha,
            prior_scale=prior_scale,
            ns=ns_l,
            **prior_kwargs,
        )

        in_region = np.logical_and(cs_g[..., 0] < 0, cs_g[..., 1] > 0)
        in_region = np.all(in_region, axis=-2)

        ns_l = ns_l[in_region[0]]

        grid_radius_l *= 2
        num_refinements += 1

    grid = make_grid(grid_l[0], grid_u[0], grid_size)  # [grid_size, p]

    (
        g_means,  # [grid_size, p, n]
        g_stds,  # [grid_size, p, n]
    ) = _get_aux(X, Y, Yhat, X_unlabeled, Yhat_unlabeled, grid=grid, split=False)

    cs_g = _mean_acs(
        g_means[..., ns - 1],
        stds=g_stds[..., ns - 1],
        prior=prior,
        alpha=alpha,
        prior_scale=prior_scale,
        ns=ns,
        **prior_kwargs,
    )  # [grid_size, p, n, 2]

    in_region = np.logical_and(cs_g[..., 0] < 0, cs_g[..., 1] > 0)  # [grid_size, p, n]
    in_region = np.all(in_region, axis=-2)  # [grid_size, n]

    if dilate_k is not None:
        in_region = dilate_mask_along_grid(in_region, k=dilate_k)

    cs = []
    for j in range(in_region.shape[-1]):
        cs_ = grid[in_region[:, j]]  # [z, p]
        cs.append(cs_)

    num_in_region = np.sum(in_region, axis=0)  # [n]

    if verbose:
        print(f"Prior {prior.__name__} - Number of points in regions: {num_in_region}")

    if np.any(num_in_region == grid.shape[0]):
        logging.warning(
            "The grid is not large enough to capture the region of interest."
        )

    if np.any(num_in_region == 0):
        logging.warning(
            "Some confidence sets are empty. Consider increasing the grid size or "
            "the grid radius."
        )

    return cs


def ppi_logistic_acs_split(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    X_unlabeled: np.ndarray,  # [N, p]
    Yhat_unlabeled: np.ndarray,  # [N],
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    delta: Optional[float] = None,
    ns: Optional[np.ndarray] = None,
    grid_center: Optional[np.ndarray] = None,  # [grid_size, p]
    grid_size: int = 1000,
    grid_relative: bool = False,
    grid_radius: float = 1.0,
    max_refinements: int = 10,
    dilate_k: Optional[int] = None,
    verbose: bool = False,
    point_estimate: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
):
    n = Y.shape[-1]
    N = Yhat_unlabeled.shape[-1]

    if ns is None:
        n = Y.shape[-1]
        ns = np.arange(1, n + 1)
        assert grid_center is not None
    else:
        assert np.all(ns[:-1] < ns[1:])  # ns must be sorted

        ns_min = ns[0]

        if grid_center is None:
            grid_center = logistic(X[: ns_min - 1], Y[: ns_min - 1])[None, :]  # [1, p]

        ns_max = ns[-1]
        X = X[:ns_max]
        Y = Y[:ns_max]
        Yhat = Yhat[:ns_max]

    if grid_relative:
        grid_radius = grid_radius * np.clip(grid_center, a_min=1e-6, a_max=None)

    ns_u = ns.copy()
    grid_radius_u = np.copy(grid_radius)
    num_refinements = 0

    while len(ns_u) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_u refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_u = grid_center + grid_radius_u  # [1, p]

        ns_u_max = ns_u[-1]

        (
            imputed_mean,  # [grid_size, p]
            rectifier_means,  # [p, n]
            imputed_std,  # [grid_size, p]
            rectifier_stds,  # [p, n]
        ) = _get_aux(
            X[:ns_u_max],
            Y[:ns_u_max],
            Yhat[:ns_u_max],
            X_unlabeled,
            Yhat_unlabeled,
            grid=grid_u,
            split=True,
        )

        in_region = _ppi_logistic_acs_split_aux(
            (
                imputed_mean,  # [grid_size, p]
                rectifier_means,  # [p, n]
                imputed_std,  # [grid_size, p]
                rectifier_stds,  # [p, n]
            ),
            prior=prior,
            grid=grid_u,
            N=N,
            ns=ns_u,
            alpha=alpha,
            delta=delta,
            point_estimate=point_estimate,
            return_cs=False,
            prior_scale=prior_scale,
            **prior_kwargs,
        )

        ns_u = ns_u[in_region[0]]

        grid_radius_u *= 2
        num_refinements += 1

    ns_l = ns.copy()
    grid_radius_l = np.copy(grid_radius)
    num_refinements = 0

    while len(ns_l) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_u refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_l = grid_center - grid_radius_l  # [1, p]

        ns_l_max = ns_l[-1]

        (
            imputed_mean,  # [grid_size, p]
            rectifier_means,  # [p, n]
            imputed_std,  # [grid_size, p]
            rectifier_stds,  # [p, n]
        ) = _get_aux(
            X[:ns_l_max],
            Y[:ns_l_max],
            Yhat[:ns_l_max],
            X_unlabeled,
            Yhat_unlabeled,
            grid=grid_l,
            split=True,
        )

        in_region = _ppi_logistic_acs_split_aux(
            (
                imputed_mean,  # [grid_size, p]
                rectifier_means,  # [p, n]
                imputed_std,  # [grid_size, p]
                rectifier_stds,  # [p, n]
            ),
            prior=prior,
            grid=grid_l,
            N=N,
            ns=ns_l,
            alpha=alpha,
            delta=delta,
            point_estimate=point_estimate,
            return_cs=False,
            prior_scale=prior_scale,
            **prior_kwargs,
        )

        ns_l = ns_l[in_region[0]]

        grid_radius_l *= 2
        num_refinements += 1

    grid = make_grid(grid_l[0], grid_u[0], grid_size)  # [grid_size, p]

    (
        imputed_mean,  # [grid_size, p]
        rectifier_means,  # [p, n]
        imputed_std,  # [grid_size, p]
        rectifier_stds,  # [p, n]
    ) = _get_aux(
        X,
        Y,
        Yhat,
        X_unlabeled,
        Yhat_unlabeled,
        grid=grid,
        split=True,
    )

    return _ppi_logistic_acs_split_aux(
        (
            imputed_mean,
            rectifier_means,
            imputed_std,
            rectifier_stds,
        ),
        prior=prior,
        grid=grid,
        N=N,
        ns=ns,
        alpha=alpha,
        delta=delta,
        point_estimate=point_estimate,
        dilate_k=dilate_k,
        verbose=verbose,
        prior_scale=prior_scale,
        **prior_kwargs,
    )


def _ppi_logistic_acs_split_aux(
    aux,
    *,
    prior: type[Prior],
    grid: np.ndarray,  # [grid_size, p]
    N: int,
    ns: Optional[np.ndarray] = None,
    alpha: float = 0.1,
    delta: Optional[float] = None,
    return_cs: bool = True,
    dilate_k: Optional[int] = None,
    verbose: bool = False,
    point_estimate: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
):
    (
        imputed_mean,  # [grid_size, p]
        rectifier_means,  # [p, n]
        imputed_std,  # [grid_size, p]
        rectifier_stds,  # [p, n]
    ) = aux

    n = rectifier_means.shape[-1]
    ns_full = np.arange(1, n + 1)

    if ns is None:
        ns = np.arange(1, n + 1)

    def _acs(delta, i):
        cs_delta = _mean_acs(
            rectifier_means[..., i],
            stds=rectifier_stds[..., i],
            prior=prior,
            ns=ns_full[i],
            alpha=delta,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [p, n, 2]

        if point_estimate:
            cs_g = cs_delta + imputed_mean[..., None, None]  # [grid_size, p, n, 2]
        else:
            cs_m = _mean_acs(
                imputed_mean[..., None],
                stds=imputed_std[..., None],
                prior=ImproperPrior,  # TODO: generalise
                ns=np.array([N]),
                alpha=alpha - delta,
            )  # [grid_size, p, 1, 2]
            cs_g = cs_delta + cs_m

        in_region = np.logical_and(
            cs_g[..., 0] < 0, cs_g[..., 1] > 0
        )  # [grid_size, p, n]
        in_region = np.all(in_region, axis=-2)  # [grid_size, p]

        if dilate_k is not None:
            in_region = dilate_mask_along_grid(in_region, k=dilate_k)

        if return_cs:
            cs = []
            for j in range(in_region.shape[-1]):
                cs_ = grid[in_region[:, j]]
                cs.append(cs_)

            num_in_region = np.sum(in_region, axis=0)  # [p]

            if verbose:
                print(
                    f"Prior {prior.__name__} - "
                    f"Number of points in regions: {num_in_region}"
                )

            if np.any(num_in_region == grid.shape[0]):
                logging.warning(
                    "The grid is not large enough to capture the region of interest."
                )

            if np.any(num_in_region == 0):
                logging.warning(
                    "Some confidence sets are empty. Consider increasing the grid size "
                    "or the grid radius."
                )

            return cs

        return in_region

    if point_estimate:
        delta = alpha

    if delta is None:
        raise NotImplementedError  # TODO: tricky in multivariate case

    return _acs(delta, ns - 1)


# def _get_aux(
#     X: np.ndarray,  # [n, p]
#     Y: np.ndarray,  # [n]
#     Yhat: np.ndarray,  # [n]
#     X_unlabeled: np.ndarray,  # [N, p]
#     Yhat_unlabeled: np.ndarray,  # [N],
#     *,
#     grid: np.ndarray,  # [grid_size, p]
#     split: bool = False,
# ):
#     n = X.shape[0]
#     ns = np.arange(1, n + 1)
#     N = X_unlabeled.shape[0]

#     all_dots = X_unlabeled @ grid.T  # [N, grid_size]
#     S = sc.expit(all_dots)  - Yhat_unlabeled[:, None]  # [N, grid_size]
#     result_transposed = (
#         X_unlabeled[:, np.newaxis, :] * S[:, :, np.newaxis]
#     )  # [N, grid_size, p]
#     imputed = result_transposed.transpose(1, 2, 0)  # [grid_size, p, N]
#     imputed_mean = np.mean(imputed, axis=-1)  # [grid_size, p]

#     rectifiers = X.T * (Yhat - Y)  # [p, n]
#     rectifier_means = np.cumsum(rectifiers, axis=-1) / ns  # [p, n]

#     if split:
#         imputed_std = np.sqrt(
#             np.sum(np.square(imputed), axis=-1) - np.square(imputed_mean) * N
#         ) / (N - 1)  # [grid_size, p]

#         rectifier_stds = np.sqrt(
#             (
#                 np.cumsum(np.square(rectifiers), axis=-1)
#                 - np.square(rectifier_means) * ns
#             ) / (ns - 1)
#         )  # [p, n]
#         rectifier_stds[..., 0] = rectifier_stds[..., 1]

#         return (
#             imputed_mean,  # [grid_size, p]
#             rectifier_means,  # [p, n]
#             imputed_std,  # [grid_size, p]
#             rectifier_stds,  # [p, n]
#         )
#     else:
#         g_means = imputed_mean[..., None] + rectifier_means  # [grid_size, p, n]

#         r = ns / N

#         imputed_vars = (
#             np.sum(np.square(imputed), axis=-1) - np.square(imputed_mean) * N
#         ) / (N - 1)  # [grid_size, p]

#         g_vars = r * imputed_vars[..., None] + (
#             np.cumsum(np.square(rectifiers), axis=-1)
#             - np.square(rectifier_means) * ns
#         ) / (ns - 2)  # [grid_size, p, n]

#         g_vars[..., 0] = g_vars[..., 2]  # NOTE: arbitrary
#         g_vars[..., 1] = g_vars[..., 2]  # NOTE: arbitrary
#         g_stds = np.sqrt(g_vars)

#         return (
#             g_means,  # [grid_size, p, n]
#             g_stds,  # [grid_size, p, n]
#         )


def _get_aux(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    X_unlabeled: np.ndarray,  # [N, p]
    Yhat_unlabeled: np.ndarray,  # [N],
    *,
    grid: np.ndarray,  # [grid_size, p]
    split: bool = False,
):
    n = X.shape[0]
    ns = np.arange(1, n + 1)
    N = X_unlabeled.shape[0]

    S = sc.expit(X_unlabeled @ grid.T)  # [N, grid_size]
    S -= Yhat_unlabeled[:, None]  # [N, grid_size]

    imputed_mean = (X_unlabeled.T @ S).T / N  # [p, grid_size]

    rectifiers = X.T * (Yhat - Y)  # [p, n]
    rectifier_means = np.cumsum(rectifiers, axis=-1) / ns  # [p, n]

    if split:
        imputed_vars = (
            np.square(S).T @ np.square(X_unlabeled)  # [p, grid_size]
            - np.square(imputed_mean) * N
        ) / (N - 1)  # [grid_size, p]
        imputed_std = np.sqrt(imputed_vars)  # [grid_size, p]

        rectifier_vars = (
            np.cumsum(np.square(rectifiers), axis=-1)  # [p, n]
            - np.square(rectifier_means) * ns
        )  # [p, n]
        rectifier_vars[..., 1:] /= ns[1:] - 1
        rectifier_vars[..., 0] = rectifier_vars[..., 1]  # NOTE: arbitrary
        rectifier_stds = np.sqrt(rectifier_vars)  # [p, n]

        return (
            imputed_mean,  # [grid_size, p]
            rectifier_means,  # [p, n]
            imputed_std,  # [grid_size, p]
            rectifier_stds,  # [p, n]
        )
    else:
        g_means = imputed_mean[..., None] + rectifier_means  # [grid_size, p, n]

        r = ns / N

        imputed_vars = (
            (np.square(S).T @ np.square(X_unlabeled))  # [p, grid_size]
            - np.square(imputed_mean) * N
        ) / (N - 1)  # [grid_size, p]

        g_vars = r * imputed_vars[..., None] + (
            np.cumsum(np.square(rectifiers), axis=-1) - np.square(rectifier_means) * ns
        )
        g_vars[..., 2:] /= ns[2:] - 2

        g_vars[..., 0] = g_vars[..., 2]  # NOTE: arbitrary
        g_vars[..., 1] = g_vars[..., 2]  # NOTE: arbitrary
        g_stds = np.sqrt(g_vars)

        return (
            g_means,  # [grid_size, p, n]
            g_stds,  # [grid_size, p, n]
        )
