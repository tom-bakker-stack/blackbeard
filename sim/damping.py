from __future__ import annotations

import jax
import jax.numpy as jnp


def rayleigh_damping(
    C1: float,
    C2: float,
    w1: float,
    w2: float,
    M: jax.Array,
    G: jax.Array,
) -> tuple[jax.Array, float, float]:
    """Build a Rayleigh (proportional) damping matrix ``D = mu*M + lambda*G``.

    The two coefficients are chosen so the modal damping ratio equals ``C1`` at
    ``w1`` and ``C2`` at ``w2``.

    Parameters
    ----------
    C1, C2 : float
        Target damping ratios at ``w1`` and ``w2`` respectively.
    w1, w2 : float
        The two frequencies [rad/s] at which the damping ratios are matched.
    M : jax.Array
        Mass matrix ``(6, 6)`` (here the constant ``M_inf``).
    G : jax.Array
        Stiffness matrix ``(6, 6)``.

    Returns
    -------
    tuple[jax.Array, float, float]
        ``(D, mu, lambda)`` -- the ``(6, 6)`` damping matrix and the two scalar
        Rayleigh coefficients.

    References
    ----------
    https://www.simscale.com/knowledge-base/rayleigh-damping-coefficients/
    """
    # zeta(w) = mu / (2 w) + lambda * w / 2, so mu pairs with 1/w and lambda with w
    mu, lmbda = jnp.linalg.solve(
        jnp.array([[1 / w1, w1], [1 / w2, w2]], dtype=jnp.float32) / 2,
        jnp.array([C1, C2], dtype=jnp.float32),
    )
    return mu * M + lmbda * G, mu, lmbda
