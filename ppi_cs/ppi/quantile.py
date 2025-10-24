from typing import Any, Optional, Tuple, Union

import numpy as np

from ..acs import _mean_acs
from ..priors import ImproperPrior, LocalGaussianPrior, Prior
from ..utils import dilate_mask_along_grid


def ppi_quantile_acs(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    q: float = 0.5,
    prior: type[Prior],
    alpha: float = 0.1,
    ns: Optional[np.ndarray] = None,
    power_tuning: bool = False,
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
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    if prior not in (ImproperPrior, LocalGaussianPrior):
        raise ValueError(
            f"Prior {prior} not supported. "
            "Only improper priors are supported by joint PPI."
        )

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
        Yhat = Yhat[:ns_max]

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
                imputed_mean,  # [1]
                rectifier_means,  # [1, n]
                estimate_stds,  # [1, n]
                _,
            ),
        ) = ppi_quantile_pointestimate(
            Y[:ns_u_max],
            Yhat[:ns_u_max],
            Yhat_unlabeled[:ns_u_max],
            grid=grid_u,
            q=q,
            power_tuning=power_tuning,
            split=False,
            return_aux=True,
        )

        g_means = imputed_mean[:, None] + rectifier_means

        cs_g = _mean_acs(
            g_means[..., ns_u - 1],
            stds=estimate_stds[..., ns_u - 1],
            prior=prior,
            alpha=alpha,
            ns=ns_u,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [1, n, 2]

        in_region = np.logical_and(cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q)  # [1, n]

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
                imputed_mean,  # [1]
                rectifier_means,  # [1, n]
                estimate_stds,  # [1, n]
                _,
            ),
        ) = ppi_quantile_pointestimate(
            Y[:ns_l_max],
            Yhat[:ns_l_max],
            Yhat_unlabeled[:ns_l_max],
            grid=grid_l,
            q=q,
            power_tuning=power_tuning,
            split=False,
            return_aux=True,
        )

        g_means = imputed_mean[:, None] + rectifier_means

        cs_g = _mean_acs(
            g_means[..., ns_l - 1],
            stds=estimate_stds[..., ns_l - 1],
            prior=prior,
            alpha=alpha,
            ns=ns_l,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [1, n, 2]

        in_region = np.logical_and(cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q)  # [1, n]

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
            imputed_mean,
            rectifier_means,
            estimate_stds,
            lam,
        ),
    ) = ppi_quantile_pointestimate(
        Y,
        Yhat,
        Yhat_unlabeled,
        grid=grid,
        q=q,
        power_tuning=power_tuning,
        split=False,
        return_aux=True,
    )

    g_means = imputed_mean[:, None] + rectifier_means

    cs_g = _mean_acs(
        g_means[..., ns - 1],
        stds=estimate_stds[..., ns - 1],
        prior=prior,
        alpha=alpha,
        ns=ns,
        prior_scale=prior_scale,
        **prior_kwargs,
    )  # [grid_size, n, 2]

    in_region = np.logical_and(cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q)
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
        return cs, (estimates, lam)
    return cs


def ppi_quantile_acs_split(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    q: float = 0.5,
    prior: type[Prior],
    alpha: float = 0.1,
    delta: Optional[float] = None,
    ns: Optional[np.ndarray] = None,
    power_tuning: bool = False,
    grid_center: Optional[float] = None,
    grid_size: int = 5000,
    grid_relative: bool = False,
    grid_radius: int = 1.0,
    max_refinements: int = 10,
    dilate_k: Optional[int] = None,
    point_estimate: bool = False,
    return_interval: bool = False,
    return_aux: bool = False,
    prior_scale: float = 1.0,
    robust: bool = False,
    **prior_kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    n = Y.shape[-1]
    N = Yhat_unlabeled.shape[-1]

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
        Yhat = Yhat[:ns_max]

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
                imputed_mean,  # [1]
                rectifier_means,  # [1, n]
                imputed_std,  # [1]
                rectifier_stds,  # [1, n]
                _,
            ),
        ) = ppi_quantile_pointestimate(
            Y[:ns_u_max],
            Yhat[:ns_u_max],
            Yhat_unlabeled[:ns_u_max],
            grid=grid_u,
            q=q,
            power_tuning=power_tuning,
            split=True,
            return_aux=True,
        )

        cs_delta = _mean_acs(
            rectifier_means[..., ns_u - 1],
            stds=rectifier_stds[..., ns_u - 1],
            prior=prior,
            ns=ns_u,
            alpha=alpha,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [1, n, 2]
        cs_g = cs_delta + imputed_mean[:, None, None]  # [1, n, 2]
        in_region = np.logical_and(cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q)  # [1, n]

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
                imputed_mean,  # [1]
                rectifier_means,  # [1, n]
                imputed_std,  # [1]
                rectifier_stds,  # [1, n]
                _,
            ),
        ) = ppi_quantile_pointestimate(
            Y[:ns_l_max],
            Yhat[:ns_l_max],
            Yhat_unlabeled[:ns_l_max],
            grid=grid_l,
            q=q,
            power_tuning=power_tuning,
            split=True,
            return_aux=True,
        )

        cs_delta = _mean_acs(
            rectifier_means[..., ns_l - 1],
            stds=rectifier_stds[..., ns_l - 1],
            prior=prior,
            ns=ns_l,
            alpha=alpha,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [1, n, 2]
        cs_g = cs_delta + imputed_mean[:, None, None]  # [1, n, 2]
        in_region = np.logical_and(cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q)  # [1, n]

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
        estimates,  # [n]
        (
            imputed_mean,  # [grid_size]
            rectifier_means,  # [grid_size, n]
            imputed_std,  # [grid_size]
            rectifier_stds,  # [grid_size, n]
            lam,
        ),
    ) = ppi_quantile_pointestimate(
        Y,
        Yhat,
        Yhat_unlabeled,
        grid=grid,
        q=q,
        power_tuning=power_tuning,
        split=True,
        return_aux=True,
    )

    ns_full = np.arange(1, ns[-1] + 1)

    def _acs(delta, i, return_interval):
        cs_delta = _mean_acs(
            rectifier_means[..., i],
            stds=rectifier_stds[..., i],
            prior=prior,
            ns=ns_full[i],
            alpha=delta,
            prior_scale=prior_scale,
            **prior_kwargs,
        )  # [grid_size, n, 2]

        if point_estimate:
            cs_g = cs_delta + imputed_mean[:, None, None]
        else:
            cs_m = _mean_acs(
                imputed_mean[:, None],
                stds=imputed_std[:, None],
                prior=ImproperPrior,  # TODO: generalise
                ns=np.array([N]),
                alpha=alpha - delta,
            )  # [grid_size, 1, 2]
            cs_g = cs_delta + cs_m

        in_region = np.logical_and(
            cs_g[..., 0] < 0 + q, cs_g[..., 1] > 0 + q
        )  # [grid_size, n]

        cs = []
        for j in range(in_region.shape[-1]):
            cs_ = grid[in_region[:, j]]

            if return_interval:
                if len(cs_) < 2:
                    cs.append((grid[0], grid[-1]))
                else:
                    cs.append((cs_[0], cs_[-1]))
            else:
                cs.append(cs_)

        if return_interval:
            cs = np.stack(cs)

        return cs

    if point_estimate:
        delta = alpha

    if delta is None:
        raise NotImplementedError

    if return_aux:
        return _acs(delta, ns - 1, return_interval=return_interval), (estimates, lam)
    return _acs(delta, ns - 1, return_interval=return_interval)


def ppi_quantile_pointestimate(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [N]
    *,
    grid: np.ndarray,  # [grid_size]
    q: float = 0.5,
    power_tuning: bool = False,
    split: bool = False,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, ...]]]:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    imputed = (Yhat_unlabeled < grid[:, None]).astype(float)  # [grid_size, N]
    imputed_mean = np.mean(imputed, axis=1)  # [grid_size]

    rectifiers = (Y < grid[:, None]).astype(float) - (Yhat < grid[:, None]).astype(
        float
    )  # [grid_size, n]
    rectifier_means = np.cumsum(rectifiers, axis=1) / ns  # [grid_size, n]

    rectified_cdf = imputed_mean[:, None] + rectifier_means  # [grid_size, n]
    minimizers = np.argmin(np.abs(rectified_cdf - q), axis=0)  # [n]
    estimates = grid[minimizers]  # [n]

    if not power_tuning:
        lam = 1.0
    else:
        # NOTE: power tuning not implemented for quantile estimation
        raise NotImplementedError

    if return_aux:
        N = Yhat_unlabeled.shape[-1]

        if split:
            imputed_std = np.sqrt(
                imputed_mean * (1 - imputed_mean) * N / (N - 1)
            )  # [grid_size]

            denom = ns - 1
            denom[0] = 1  # to avoid div by zero
            rectifier_stds = np.sqrt(
                (
                    np.cumsum(np.square(rectifiers), axis=1)
                    - np.square(rectifier_means) * ns
                )
                / denom
            )  # [grid_size, n]
            rectifier_stds[:, 0] = rectifier_stds[:, 1]  # NOTE: arbitrary

            return (
                estimates,  # [n]
                (
                    imputed_mean,  # [grid_size]
                    rectifier_means,  # [grid_size, n]
                    imputed_std,  # [grid_size]
                    rectifier_stds,  # [grid_size, n]
                    lam,
                ),
            )
        else:
            r = ns / N

            imputed_vars = (
                np.sum(np.square(imputed), axis=-1) - np.square(imputed_mean) * N
            ) / (N - 1)  # [grid_size]

            denom = ns - 2
            denom[0:2] = 1  # to avoid div by zero
            estimate_vars = (
                r * imputed_vars[:, None]
                + (
                    np.cumsum(np.square(rectifiers), axis=-1)
                    - np.square(rectifier_means) * ns
                )
                / denom
            )

            estimate_vars[:, 0] = estimate_vars[:, 2]  # NOTE: arbitrary
            estimate_vars[:, 1] = estimate_vars[:, 2]  # NOTE: arbitrary
            estimate_stds = np.sqrt(estimate_vars)

            return (
                estimates,  # [n]
                (
                    imputed_mean,  # []
                    rectifier_means,  # [n]
                    estimate_stds,  # [n]
                    lam,
                ),
            )

    return estimates  # [n]
