from typing import Any, Optional, Tuple, Union

import numpy as np

from ..acs import _mean_acs
from ..priors import Prior
from ..utils import dilate_mask_along_grid, maybe_squeeze


# TODO: batching is possible here, but not implemented yet
def classical_quantile_acs(
    Y: np.ndarray,  # [n]
    *,
    q: float = 0.5,
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    grid_center: Optional[float] = None,
    grid_size: int = 5000,
    grid_relative: bool = False,
    grid_radius: int = 1.0,
    max_refinements: int = 10,
    dilate_k: Optional[int] = None,
    return_interval: bool = False,
    return_aux: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray]]]:
    n = Y.shape[-1]

    if ns is None:
        ns = np.arange(1, n + 1)
        assert grid_center is not None
    else:
        assert np.all(ns[:-1] < ns[1:])  # ns must be sorted

        ns_min = ns[0]

        if grid_center is None:
            grid_center = np.median(Y[: ns_min - 1])  # scalar

        ns_max = ns[-1]
        Y = Y[:ns_max]

    if grid_relative:
        grid_radius = grid_radius * np.clip(grid_center, a_min=1e-6, a_max=None)

    ns_u = ns.copy()
    grid_radius_u = np.copy(grid_radius)[None]  # [1]
    num_refinements = 0

    while len(ns_u) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_u refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_u = grid_center + grid_radius_u  # [1]

        ns_u_max = ns_u[-1]

        (
            _,
            (
                cdf_means,  # [grid_size, n]
                cdf_stds,  # [grid_size, n]
            ),
        ) = classical_quantile_pointestimate(
            Y[:ns_u_max],
            grid=grid_u,
            q=q,
            return_aux=True,
        )

        acs_g = _mean_acs(
            cdf_means[..., ns_u - 1],  # [grid_size, n]
            stds=cdf_stds[..., ns_u - 1],  # [grid_size, n]
            prior=prior,
            alpha=alpha,
            ns=ns_u,  # [n]
            prior_scale=prior_scale,  # float
            **prior_kwargs,
        )  # [grid_size, n, 2]

        in_region = np.logical_and(
            acs_g[..., 0] < 0 + q, acs_g[..., 1] > 0 + q
        )  # [grid_size, n]

        ns_u = ns_u[in_region[0]]

        grid_radius_u *= 2
        num_refinements += 1

    ns_l = ns.copy()
    grid_radius_l = np.copy(grid_radius)[None]  # [1]
    num_refinements = 0

    while len(ns_l) > 0:
        if num_refinements >= max_refinements:
            raise ValueError(
                "Maximum number of grid_l refinements reached. Try increasing the "
                "initial grid size or the maximum number of refinements."
            )

        grid_l = grid_center - grid_radius_l  # [1]

        ns_l_max = ns_l[-1]

        (
            _,
            (
                cdf_means,  # [grid_size, n]
                cdf_stds,  # [grid_size, n]
            ),
        ) = classical_quantile_pointestimate(
            Y[:ns_l_max],
            grid=grid_l,
            q=q,
            return_aux=True,
        )

        acs_g = _mean_acs(
            cdf_means[..., ns_l - 1],  # [grid_size, n]
            stds=cdf_stds[..., ns_l - 1],  # [grid_size, n]
            prior=prior,
            alpha=alpha,
            ns=ns_l,  # [n]
            prior_scale=prior_scale,  # float
            **prior_kwargs,
        )  # [grid_size, n, 2]

        in_region = np.logical_and(
            acs_g[..., 0] < 0 + q, acs_g[..., 1] > 0 + q
        )  # [grid_size, n]

        ns_l = ns_l[in_region[0]]

        grid_radius_l *= 2
        num_refinements += 1

    grid = np.concatenate(
        [
            np.linspace(grid_l[0], grid_center, grid_size // 2, endpoint=False),
            np.linspace(grid_center, grid_u[0], grid_size // 2),
        ],
        axis=0,
    )  # [grid_size]

    (
        estimates,
        (
            cdf_means,  # [grid_size, n]
            cdf_stds,  # [grid_size, n]
        ),
    ) = classical_quantile_pointestimate(Y, grid=grid, q=q, return_aux=True)

    acs_g = _mean_acs(
        cdf_means[..., ns - 1],  # [grid_size, n]
        stds=cdf_stds[..., ns - 1],  # [grid_size, n]
        prior=prior,
        alpha=alpha,
        ns=ns,  # [n]
        prior_scale=prior_scale,  # float
        **prior_kwargs,
    )  # [grid_size, n, 2]

    in_region = np.logical_and(
        acs_g[..., 0] < 0 + q, acs_g[..., 1] > 0 + q
    )  # [grid_size, n]

    if dilate_k is not None:
        in_region = dilate_mask_along_grid(in_region, k=dilate_k)

    cs = []
    for j in range(in_region.shape[-1]):
        cs_ = grid[in_region[:, j]]

        if return_interval:
            if len(cs_) < 2:
                cs.append((-np.inf, np.inf))
            else:
                cs.append((cs_[0], cs_[-1]))
        else:
            cs.append(cs_)

    if return_interval:
        cs = np.stack(cs)

    if return_aux:
        return cs, (estimates,)
    return cs


def classical_quantile_pointestimate(
    Y: np.ndarray,  # [n] | [b, n]
    *,
    grid: np.ndarray,
    q: float = 0.5,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray]]]:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)
    grid_size = grid.shape[0]

    Y = np.reshape(Y, (-1, n))  # [b, n]
    grid = np.reshape(grid, (grid_size, -1))  # [grid_size, 1] | [grid_size, b]

    cdf = Y < grid[..., None]  # [grid_size, b, n]
    cdf_means = np.cumsum(cdf, axis=-1).astype(float) / ns  # [grid_size, b, n]
    minimizers = np.argmin(np.abs(cdf_means - q), axis=0)  # [b, n]
    estimates = grid[..., None][minimizers]  # [b, n]

    grid = maybe_squeeze(grid, axis=-1)  # [grid_size] | [grid_size, b]
    estimates = maybe_squeeze(estimates, axis=-2)  # [n] | [b, n]
    cdf = maybe_squeeze(cdf, axis=-2)  # [grid_size, n] | [grid_size, b, n]
    cdf_means = maybe_squeeze(cdf_means, axis=-2)  # [grid_size, n] | [grid_size, b, n]

    if return_aux:
        denom = ns - 1
        denom[0] = 1  # to avoid div by zero
        cdf_stds = np.sqrt(
            (
                np.cumsum(np.square(cdf), axis=-1)  # [grid_size, n] | [grid_size, b, n]
                - np.square(cdf_means) * ns  # [grid_size, n] | [grid_size, b, n]
            )
            / denom
        )  # [grid_size, n] | [grid_size, b, n]
        cdf_stds[..., 0] = cdf_stds[..., 1]  # NOTE: arbitrary

        return estimates, (cdf_means, cdf_stds)
    return estimates
