from typing import Any, Optional, Tuple, Union

import numpy as np
import scipy.optimize.elementwise as oe

from ..acs import _mean_acs
from ..priors import ImproperPrior, LocalGaussianPrior, Prior


def ppi_mean_acs(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    power_tuning: bool = False,
    return_aux: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    if prior not in (ImproperPrior, LocalGaussianPrior):
        raise ValueError(
            f"Prior {prior} not supported. "
            "Only improper priors are supported by joint PPI."
        )

    (
        estimates,
        (
            imputed_mean,
            rectifier_means,
            estimate_stds,
            lam,
        ),
    ) = ppi_mean_pointestimate(
        Y,
        Yhat,
        Yhat_unlabeled,
        power_tuning=power_tuning,
        split=False,
        return_aux=True,
    )

    cs = _mean_acs(
        estimates,
        stds=estimate_stds,
        prior=prior,
        alpha=alpha,
        prior_scale=prior_scale,
        **prior_kwargs,
    )

    if return_aux:
        return cs, (estimates, lam)
    return cs


def ppi_mean_acs_split(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    prior: type[Prior],
    alpha: float = 0.1,
    delta: Optional[float] = None,
    power_tuning: bool = False,
    point_estimate: bool = False,
    N_infinity: bool = False,  # used for some simulations
    return_aux: bool = False,
    prior_scale: float = 1.0,
    **prior_kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    N = Yhat_unlabeled.shape[-1]

    if N_infinity:
        assert point_estimate  # no uncertainty on m

    (
        estimates,
        (
            imputed_mean,
            rectifier_means,
            imputed_std,
            rectifier_stds,
            lam,
        ),
    ) = ppi_mean_pointestimate(
        Y,
        Yhat,
        Yhat_unlabeled,
        power_tuning=power_tuning,
        split=True,
        N_infinity=N_infinity,
        return_aux=True,
    )

    def _acs(delta, rectifier_means, rectifier_stds):
        cs_delta = _mean_acs(
            rectifier_means,
            stds=rectifier_stds,
            prior=prior,
            alpha=delta,
            prior_scale=prior_scale,
            **prior_kwargs,
        )

        if point_estimate:
            cs = cs_delta + imputed_mean
        else:
            cs_alpha_delta = _mean_acs(
                np.array([imputed_mean]),
                stds=np.array([imputed_std]),
                prior=ImproperPrior,  # TODO: generalise
                ns=np.array([N]),
                alpha=alpha - delta,
            )
            cs = cs_delta + cs_alpha_delta

        return cs

    if point_estimate:
        delta = alpha

    if delta is None:

        def _cs_length(delta, *args):
            cs = _acs(delta, *args)
            return np.diff(cs, axis=-1).squeeze(axis=-1)

        bracket = oe.bracket_minimum(
            f=_cs_length,
            xm0=alpha / 2,
            xl0=np.finfo(float).eps,
            xr0=np.nextafter(alpha, 0.0),
            xmin=0.0,
            xmax=alpha,
            args=(rectifier_means, rectifier_stds),
        ).bracket
        sol = oe.find_minimum(
            _cs_length,
            bracket,
            args=(rectifier_means, rectifier_stds),
        )
        delta = sol.x
        unsuccessful = ~sol.success
        delta[unsuccessful] = np.where(
            (
                _cs_length(
                    np.finfo(float).eps,
                    rectifier_means[unsuccessful],
                    rectifier_stds[unsuccessful],
                )
                < _cs_length(
                    np.nextafter(alpha, 0.0),
                    rectifier_means[unsuccessful],
                    rectifier_stds[unsuccessful],
                )
            ),
            np.finfo(float).eps,
            np.nextafter(alpha, 0.0),
        )

    if return_aux:
        return _acs(delta, rectifier_means, rectifier_stds), (estimates, lam)
    return _acs(delta, rectifier_means, rectifier_stds)


def ppi_mean_pointestimate(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    power_tuning: bool = False,
    split: bool = False,
    N_infinity: bool = False,  # used for some simulations
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, ...]]]:
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

    imputed_mean = np.mean(Yhat_unlabeled)

    if not power_tuning:
        lam = 1.0

    if power_tuning or return_aux:
        # \lam = Cov(Y, Yhat) / Var(Yhat)
        Y_means = np.cumsum(Y) / ns
        Yhat_means = np.cumsum(Yhat) / ns

        if power_tuning:
            lam = np.zeros(n)

            num = np.cumsum(Y * Yhat) - Y_means * Yhat_means * ns
            denom = np.cumsum(np.square(Yhat)) - np.square(Yhat_means) * ns

            lam[denom != 0.0] = num[denom != 0.0] / denom[denom != 0.0]

    if isinstance(lam, float):
        rectifier_means = np.cumsum(Y - lam * Yhat) / ns  # [n]
    else:
        rectifier_means = (np.cumsum(Y) - lam * np.cumsum(Yhat)) / ns  # [n]

    rectifier_means += (lam - 1.0) * imputed_mean

    estimates = imputed_mean + rectifier_means  # [n]

    if return_aux:
        N = Yhat_unlabeled.shape[-1]

        if split:
            imputed_std = np.sqrt(
                (np.sum(np.square(Yhat_unlabeled)) - np.square(imputed_mean) * N)
                / (N - 1)
            )

            if N_infinity:
                if power_tuning:
                    rectifier_vars = (
                        np.cumsum(np.square(Y))
                        - 2 * lam * np.cumsum(Y * Yhat)
                        + np.square(lam) * np.cumsum(np.square(Yhat))
                        - np.square(Y_means - lam * Yhat_means) * ns
                    )
                    rectifier_vars[2:] /= ns[2:] - 2
                    rectifier_vars[0:2] = rectifier_vars[2]  # NOTE: arbitrary
                else:
                    rectifier_vars = (
                        np.cumsum(np.square(Y - Yhat))
                        - np.square(Y_means - Yhat_means) * ns
                    )
                    rectifier_vars[1:] /= ns[1:] - 1
                    rectifier_vars[0] = rectifier_vars[1]  # NOTE: arbitrary
            else:
                rectifier_vars = (
                    np.cumsum(np.square(Y - Yhat))
                    - np.square(Y_means - Yhat_means) * ns
                )
                rectifier_vars[1:] /= ns[1:] - 1

                if power_tuning:
                    r = ns / N

                    imputed_vars = (
                        np.cumsum(np.square(Y))
                        - 2 * lam * np.cumsum(Y * Yhat)
                        + np.square(lam) * np.cumsum(np.square(Yhat))
                        - np.square(Y_means - lam * Yhat_means) * ns
                    )
                    imputed_vars[2:] /= ns[2:] - 2

                    rectifier_vars = r * rectifier_vars + (1 - r) * imputed_vars

                    rectifier_vars[0:2] = rectifier_vars[2]  # NOTE: arbitrary
                else:
                    rectifier_vars[0] = rectifier_vars[1]  # NOTE: arbitrary

            rectifier_stds = np.sqrt(rectifier_vars)  # [n]

            return (
                estimates,  # [n]
                (
                    imputed_mean,  # []
                    rectifier_means,  # [n]
                    imputed_std,  # []
                    rectifier_stds,  # [n]
                    lam,
                ),
            )
        else:
            if N_infinity:
                if power_tuning:
                    estimate_vars = (
                        np.cumsum(np.square(Y))
                        - 2 * lam * np.cumsum(Y * Yhat)
                        + np.square(lam) * np.cumsum(np.square(Yhat))
                        - np.square(Y_means - lam * Yhat_means) * ns
                    ) / (ns - 2)
                else:
                    estimate_vars = (
                        np.cumsum(np.square(Y - Yhat))
                        - np.square(Y_means - Yhat_means) * ns
                    ) / (ns - 2)

                estimate_vars[0:2] = estimate_vars[2]  # NOTE: arbitrary
            else:
                r = ns / N

                if power_tuning:
                    Y_vars = (np.cumsum(np.square(Y)) - np.square(Y_means) * ns) / (
                        ns - 1
                    )

                    estimate_vars = r * Y_vars + (1 - r) * (
                        np.cumsum(np.square(Y))
                        - 2 * lam * np.cumsum(Y * Yhat)
                        + np.square(lam) * np.cumsum(np.square(Yhat))
                        - np.square(Y_means - lam * Yhat_means) * ns
                    ) / (ns - 2)
                else:
                    Yhat_unlabeled_vars = (
                        np.sum(np.square(Yhat_unlabeled)) - np.square(imputed_mean) * N
                    ) / (N - 1)  # []

                    estimate_vars = r * Yhat_unlabeled_vars + (
                        np.cumsum(np.square(Y - Yhat))
                        - np.square(Y_means - Yhat_means) * ns
                    ) / (ns - 2)

                estimate_vars[0:2] = estimate_vars[2]  # NOTE: arbitrary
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
