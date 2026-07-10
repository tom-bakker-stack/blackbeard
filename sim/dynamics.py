from __future__ import annotations

import jax
import jax.numpy as jnp


def step(
    eta: jax.Array,
    v: jax.Array,
    M_inv: jax.Array,
    D: jax.Array,
    G: jax.Array,
    tau: jax.Array,
    dt: float,
) -> jax.Array:
    """Advance the state ``[eta, v]`` by one semi-implicit (symplectic) Euler step.

    Parameters
    ----------
    eta : jax.Array
        Pose ``(6,)`` -- ``[surge, sway, heave, roll, pitch, yaw]``
        [m, m, m, rad, rad, rad].
    v : jax.Array
        Body velocity ``(6,)`` [m/s, rad/s].
    M_inv : jax.Array
        Inverse total-mass matrix ``(6, 6)``.
    D : jax.Array
        Damping matrix ``(6, 6)``.
    G : jax.Array
        Hydrostatic stiffness matrix ``(6, 6)``.
    tau : jax.Array
        Generalised external force ``(6,)`` (wave load).
    dt : float
        Time step [s].

    Returns
    -------
    jax.Array
        The next state ``[eta_next, v_next]`` stacked into a ``(12,)`` array.
    """
    assert eta.shape == v.shape == tau.shape == (6,)
    assert M_inv.shape == D.shape == G.shape == (6, 6)
    # Semi-implicit (symplectic) Euler: update the velocity first, then advance
    # the pose with the *new* velocity. Forward Euler is unconditionally unstable
    # for the oscillatory restoring terms and blows the simulation up; this
    # scheme stays bounded for the high natural frequencies of the model hull.
    v_next = v + dt * M_inv @ (tau - D @ v - G @ eta)
    return jnp.hstack([
        eta + dt * v_next,
        v_next,
    ])
