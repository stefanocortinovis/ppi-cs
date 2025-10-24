import functools as ft
from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import jax.scipy.stats as jstats
import numpy as np
import scipy.optimize.elementwise as oe
import scipy.stats as stats
from quadax import quadgk

jax.config.update("jax_enable_x64", True)


# TODO: extend to non-zero prior mean
class Prior(ABC):
    @staticmethod
    @abstractmethod
    def log_f_tilde(ybar: float, n: int, scale: float = 1.0) -> float:
        """
        Log of the marginal likelihood of ybar_n ~ N(ybar; theta, 1/n) under
        a zero-mean prior \pi(theta; s) with scale parameter s:
            log \widetilde f(ybar; n, s) = log \int N(ybar; theta, 1/n)
                                                \pi(theta; s) dtheta
        """
        raise NotImplementedError


class GaussianPrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, scale: float = 1.0) -> float:
        return stats.norm.logpdf(ybar, loc=0.0, scale=np.sqrt(np.square(scale) + 1 / n))


class LocalGaussianPrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, theta0: float, scale: float = 1.0) -> float:
        return stats.norm.logpdf(
            ybar, loc=theta0, scale=np.sqrt(np.square(scale) + 1 / n)
        )


class ImproperPrior(Prior):
    @staticmethod
    def log_f_tilde(self, ybar: float, n: int, scale: float = 1.0) -> float:
        return -0.5 * np.log(2 * np.pi) - np.log(scale)

    @staticmethod
    def g(c: float) -> float:
        c = np.asarray(c)
        res = np.ones_like(c)
        mask = c > 1.0
        _c = c[mask]
        res[mask] = 2 * np.sqrt(np.log(_c) / np.pi) / _c + 2 * (
            1 - stats.norm.cdf(np.sqrt(2 * np.log(_c)))
        )

        return res

    @staticmethod
    def g_inv(alpha: float) -> float:
        alpha = np.asarray(alpha)

        def objective(c: float, alpha: float) -> float:
            return ImproperPrior.g(c) - alpha

        bracket = oe.bracket_root(
            f=objective,
            xl0=np.ones_like(alpha),
            xmin=np.ones_like(alpha),
            args=(alpha,),
        ).bracket

        return oe.find_root(objective, bracket, args=(alpha,)).x


class LaplacePrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, scale: float = 1.0) -> float:
        n_sqrt = np.sqrt(n)
        ybar_scaled = ybar / scale
        return (
            1 / (2 * n * np.square(scale))
            - np.log(2 * scale)
            + np.logaddexp(
                ybar_scaled + stats.norm.logcdf(-n_sqrt * ybar - 1 / (n_sqrt * scale)),
                -ybar_scaled + stats.norm.logcdf(n_sqrt * ybar - 1 / (n_sqrt * scale)),
            )
        )


class HorseshoePrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, scale: float = 1.0) -> float:
        return np.log(
            np.array(
                _f_sufficient_horseshoe(
                    jnp.array(ybar),
                    jnp.array(n),
                    jnp.array(scale),
                )
                .squeeze()
                .block_until_ready()
            )
        )


class TStudentPrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, df: float, scale: float = 1.0) -> float:
        f_tilde = np.array(
            _f_sufficient_tstudent(
                jnp.array(ybar),
                jnp.array(n),
                jnp.array(df),
                jnp.array(scale),
            )
            .squeeze()
            .block_until_ready()
        )
        f_tilde[f_tilde == 0] = np.finfo(float).tiny
        return np.log(f_tilde)


class MultivariateGaussianPrior(Prior):
    @staticmethod
    def log_f_tilde(ybar: float, n: int, d: int, scale: float = 1.0) -> float:
        scale = np.broadcast_to(scale, (d,))
        return stats.norm.logpdf(
            ybar, loc=0.0, scale=np.sqrt(np.square(scale) + 1 / n)
        ).sum(axis=-1)


@jax.jit
@ft.partial(jnp.vectorize, excluded=(2,), signature="(),()->()")
def _f_sufficient_horseshoe(ybar: float, n: int, scale: float) -> float:
    return quadgk(
        lambda nu: 2
        * jstats.cauchy.pdf(nu)
        * jstats.norm.pdf(
            ybar, loc=0.0, scale=jnp.sqrt(1 / n + jnp.square(scale * nu))
        ),
        [0.0, jnp.inf],
        epsabs=1e-8,
        epsrel=1e-8,
        order=61,
    )[0]


@jax.jit
@ft.partial(jnp.vectorize, excluded=(2, 3), signature="(),()->()")
def _f_sufficient_tstudent(ybar: float, n: int, df: float, scale: float) -> float:
    return quadgk(
        lambda nu: jstats.gamma.pdf(nu, a=df / 2, scale=2 / df)
        * jstats.norm.pdf(
            ybar, loc=0.0, scale=jnp.sqrt(1 / n + jnp.square(scale) / nu)
        ),
        [0.0, jnp.inf],
        epsabs=1e-8,
        epsrel=1e-8,
        order=61,
    )[0]
