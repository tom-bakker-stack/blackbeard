from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp

from config import Config
from hydro.coefficients import (
    AddedMass,
    ExcitationForce,
    HydrostaticStiffness,
    InertiaMatrix,
    RadiationDamping,
)

@dataclass
class Ship:
    """Container for a vessel's hydrodynamic coefficients.

    Parameters
    ----------
    M : InertiaMatrix
        Rigid-body inertia matrix.
    G : HydrostaticStiffness
        Hydrostatic restoring stiffness.
    A : AddedMass
        Frequency-dependent added mass.
    B : RadiationDamping
        Frequency-dependent radiation damping.
    F : ExcitationForce
        Complex wave-excitation force transfer function.
    """

    M: InertiaMatrix
    G: HydrostaticStiffness
    A: AddedMass
    B: RadiationDamping
    F: ExcitationForce

    @classmethod
    def from_config(cls, config: Config) -> "Ship":
        """Load every coefficient table referenced by the configuration.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        Ship
            A fully populated ship.
        """
        return cls(
            M=InertiaMatrix.from_config(config),        # type: ignore  - we can do this given from_config creates a class instance
            G=HydrostaticStiffness.from_config(config), # type: ignore
            A=AddedMass.from_config(config),            # type: ignore
            B=RadiationDamping.from_config(config),     # type: ignore
            F=ExcitationForce.from_config(config),      # type: ignore
        )

    @cached_property
    def M_inf(self) -> jax.Array:
        """Constant total-mass matrix ``M + A(inf)`` used in the linearised EOM.

        Returns
        -------
        jax.Array
            The ``(6, 6)`` rigid-plus-infinite-frequency-added-mass matrix.
        """
        return self.M.matrix + self.A.infinite_frequency()

    @cached_property
    def M_inv(self) -> jax.Array:
        """Inverse of :attr:`M_inf`.

        Returns
        -------
        jax.Array
            The ``(6, 6)`` inverse mass matrix.
        """
        return jnp.linalg.inv(self.M_inf)
