from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp

from config import Config


def jonswap(
    f: jax.Array,
    fm: float,
    alpha: float = 0.0081,
    g: float = 9.81,
    gamma: float = 3.3,
    s1: float = 0.07,
    s2: float = 0.09,
) -> jax.Array:
    """Evaluate the JONSWAP wave energy density spectrum ``S(f)``.

    Parameters
    ----------
    f : jax.Array
        Frequencies [Hz].
    fm : float
        Peak (modal) frequency [Hz].
    alpha : float, optional
        Phillips constant, by default ``0.0081``.
    g : float, optional
        Gravitational acceleration [m/s²], by default ``9.81``.
    gamma : float, optional
        Peak-enhancement factor, by default ``3.3``.
    s1, s2 : float, optional
        Spectral width parameters below/above the peak.

    Returns
    -------
    jax.Array
        Spectral density ``S(f)`` [m²/Hz].
    """
    s = jnp.where(f <= fm, s1, s2)
    fdfm = f / fm
    return (
        ((alpha * g**2) / (16 * jnp.pi**4))
        * f**(-5)
        * jnp.exp(-(5 / 4) * fdfm**(-4))
        * gamma ** jnp.exp(-(fdfm - 1)**2 / (2 * s**2))
    )


@dataclass
class WaveEnvironment:
    """A discretised irregular sea state and its harmonic realisation.

    Parameters
    ----------
    Hs : float
        Significant wave height [m]. The JONSWAP spectrum is rescaled so the
        realisation's significant height (``4*sqrt(m0)``) matches this value.
    Tp : float
        Peak wave period [s]; the peak frequency is ``1 / Tp``.
    components : int
        Number of harmonic components used to discretise the spectrum.
    f_min, f_max : float
        Frequency band [Hz] over which the components are spread.
    seed : int
        PRNG seed for the random phases and headings (reproducible realisation).
    """

    Hs: float
    Tp: float
    components: int
    f_min: float
    f_max: float
    seed: int

    # Derived, filled in __post_init__.
    f: jax.Array = field(init=False)
    wk: jax.Array = field(init=False)
    S: jax.Array = field(init=False)
    Ak: jax.Array = field(init=False)
    directions: jax.Array = field(init=False)
    phases: jax.Array = field(init=False)

    @classmethod
    def from_config(cls, config: Config) -> "WaveEnvironment":
        """Build the wave environment from the ``simulation.waves`` config block.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        WaveEnvironment
            The realised sea state.
        """
        w = config["simulation"]["waves"]
        return cls(
            Hs=float(w["Hs"]),
            Tp=float(w["Tp"]),
            components=int(w["components"]),
            f_min=float(w["f_min"]),
            f_max=float(w["f_max"]),
            seed=int(config["simulation"]["seed"]),
        )

    def __post_init__(self):
        # Component grid (Hz) and its angular-frequency counterpart.
        self.f = jnp.linspace(self.f_min, self.f_max, self.components)
        df = self.f[1] - self.f[0]
        self.wk = 2 * jnp.pi * self.f
        # Spectrum and per-component amplitudes.
        #   A_k = sqrt(2 S(f) df) is the standard harmonic amplitude; expressed in
        #   Hz throughout so the spectrum and spacing stay unit-consistent.
        self.S = jonswap(self.f, 1.0 / self.Tp)
        # Rescale the spectrum so the realisation's significant height matches Hs
        # (Hs = 4*sqrt(m0), with m0 = integral of S the zeroth spectral moment).
        m0 = jnp.sum(self.S) * df
        self.S = self.S * (self.Hs / (4.0 * jnp.sqrt(m0))) ** 2
        self.Ak = jnp.sqrt(2 * self.S * df)
        # Random headings and phases (reproducible).
        keys = jax.random.split(jax.random.PRNGKey(self.seed), 3)
        self.directions = jax.random.uniform(keys[1], (self.components,)) * 2 * jnp.pi
        self.phases = jax.random.uniform(keys[2], (self.components,)) * 2 * jnp.pi

    def elevation(self, t: jax.Array) -> jax.Array:
        """Free-surface elevation of the realisation at time(s) ``t``.

        Parameters
        ----------
        t : jax.Array
            Query times ``(n,)`` [s].

        Returns
        -------
        jax.Array
            Surface elevation ``(n,)`` [m].
        """
        return jax.vmap(lambda ti: jnp.sum(self.Ak * jnp.cos(ti * self.wk + self.phases)))(t)

    def tau(self, t: float, F: Callable[[jax.Array], jax.Array], heading: float) -> jax.Array:
        """Generalised wave load on the ship at time ``t``.

        Parameters
        ----------
        t : float
            Time [s].
        F : Callable
            Complex excitation-force transfer function ``F(omega, dir) -> (6,)``,
            i.e. an :class:`~hydro.coefficients.ExcitationForce`.
        heading : float
            Current ship heading (yaw) [rad], used to form the wave direction
            relative to the vessel.

        Returns
        -------
        jax.Array
            Generalised force ``(6,)`` acting on the 6 DOF.
        """
        # Relative wave angle
        rel_dir = jnp.abs(jnp.mod(self.directions - heading - jnp.pi + jnp.pi, 2 * jnp.pi) - jnp.pi)
        # FTF given direction and frequency
        FTF = F(jnp.vstack((self.wk, rel_dir)).T).T  # (6, components)
        # Computing wave induced forces
        return jnp.sum(
            jnp.abs(FTF) * self.Ak * jnp.cos(self.wk * t + jnp.angle(FTF) + self.phases),
            axis=1,
        )
