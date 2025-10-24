import logging
from typing import Any, Optional

import numpy as np
import scipy.optimize.elementwise as oe
import scipy.special as sc
from sklearn.linear_model import LogisticRegression

from ..acs import _mean_acs
from ..priors import Prior
from ..utils import dilate_mask_along_grid, make_grid


# TODO: add warning if grid_center is not contained in the CS
def classical_logistic_acs(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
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
            grid=grid_u,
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

        grid_l = grid_center - grid_radius_l

        ns_l_max = ns_l[-1]

        g_means, g_stds = _get_aux(
            X[:ns_l_max],
            Y[:ns_l_max],
            grid=grid_l,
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
    ) = _get_aux(X, Y, grid=grid)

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
        # NOTE: makes proper sense only if p = 1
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


# NOTE: not used atm, but could be useful if we want to allow
# for different grid centering for each n
def classical_logistic_pointestimate(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
    *,
    return_aux: bool = False,
):
    n, p = X.shape
    ns = np.arange(1, n + 1)
    i = ns - 1

    W = X * Y[:, None]  # [n, p]
    XtY = np.cumsum(W, axis=0)  # [n, p]

    def root(
        theta: np.ndarray,  # [n, p]
        i: np.ndarray,  # [n]
    ):
        X_ = X[i]
        XtY_ = XtY[i]

        theta = theta[..., None]

        H = sc.expit(X_ @ theta.T)  # [n, n]
        P = X_.T[:, :, None] * H
        C = np.cumsum(P, axis=1)
        Z_T = np.einsum("jii->ji", C)
        Z = Z_T.T

        return np.squeeze(Z - XtY_, axis=-1)

    bracket = oe.bracket_root(root, np.array([0.0]), args=(i,)).bracket
    estimates = oe.find_root(root, bracket, args=(i,)).root  # [n, p]

    return estimates.T


def _get_aux(
    X: np.ndarray,  # [n, p]
    Y: np.ndarray,  # [n]
    *,
    grid: np.ndarray,  # [grid_size, p]
):
    n = X.shape[0]
    ns = np.arange(1, n + 1)

    all_dots = X @ grid.T  # [n, grid_size]
    S = sc.expit(all_dots) - Y[:, None]  # [n, grid_size]
    result_transposed = X[:, np.newaxis, :] * S[:, :, np.newaxis]  # [n, grid_size, p]
    g = result_transposed.transpose(1, 2, 0)  # [grid_size, p, n]

    g_means = np.cumsum(g, axis=-1) / ns  # [grid_size, p, n]
    g_vars = (
        np.cumsum(np.square(g), axis=-1)  # [grid_size, p, n]
        - np.square(g_means) * ns
    )
    g_vars[..., 1:] /= ns[1:] - 1
    g_stds = np.sqrt(g_vars)  # [grid_size, p, n]
    g_stds[..., 0] = g_stds[..., 1]

    return (
        g_means,
        g_stds,
    )


def logistic(X, Y):
    regression = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=10000,
        tol=1e-8,
        fit_intercept=False,
    ).fit(X, Y)
    return regression.coef_.squeeze(axis=0)
