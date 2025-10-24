from typing import Optional, Tuple, Union

import numpy as np
import scipy.optimize.elementwise as oe
import scipy.stats as stats

from ..ppi.mean import ppi_mean_pointestimate


def ppi_mean_ci(
    Y: np.ndarray,  # [n]
    Yhat: np.ndarray,  # [n]
    Yhat_unlabeled: np.ndarray,  # [n]
    *,
    alpha: float = 0.1,
    delta: Optional[float] = None,
    lam: Optional[float] = None,
    clip_lam: bool = True,
    point_estimate: bool = False,
    return_aux: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    N = Yhat_unlabeled.shape[-1]
    n = Y.shape[-1]
    ns = np.arange(1, n + 1)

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
        lam=lam,
        clip_lam=clip_lam,
        return_aux=True,
    )

    def _ci(delta, rectifier_means, rectifier_stds, ns):
        l_delta = rectifier_stds / np.sqrt(ns) * stats.norm.ppf(delta / 2)
        ci_delta = np.stack(
            [rectifier_means + l_delta, rectifier_means - l_delta], axis=-1
        )  # [n, 2]
        ci_delta += imputed_mean

        if not point_estimate:
            l_f = imputed_std / np.sqrt(N) * stats.norm.ppf((alpha - delta) / 2)
            ci_delta[..., 0] += l_f
            ci_delta[..., 1] -= l_f

        return ci_delta

    if point_estimate:
        delta = alpha

    if delta is None:

        def _ci_length(delta, *args):
            ci = _ci(delta, *args)
            return np.diff(ci, axis=-1).squeeze(axis=-1)

        bracket = oe.bracket_minimum(
            f=_ci_length,
            xm0=alpha / 2,
            xl0=np.finfo(float).eps,
            xr0=np.nextafter(alpha, 0.0),
            xmin=0.0,
            xmax=alpha,
            args=(rectifier_means, rectifier_stds, ns),
        ).bracket
        sol = oe.find_minimum(
            _ci_length,
            bracket,
            args=(rectifier_means, rectifier_stds, ns),
        )
        delta = sol.x
        unsuccessful = ~sol.success
        delta[unsuccessful] = np.where(
            (
                _ci_length(
                    np.finfo(float).eps,
                    rectifier_means[unsuccessful],
                    rectifier_stds[unsuccessful],
                    ns[unsuccessful],
                )
                < _ci_length(
                    np.nextafter(alpha, 0.0),
                    rectifier_means[unsuccessful],
                    rectifier_stds[unsuccessful],
                    ns[unsuccessful],
                )
            ),
            np.finfo(float).eps,
            np.nextafter(alpha, 0.0),
        )

    if return_aux:
        return _ci(delta, rectifier_means, rectifier_stds, ns), (estimates, lam)
    return _ci(delta, rectifier_means, rectifier_stds, ns)
