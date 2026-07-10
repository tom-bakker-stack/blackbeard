from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

from config import Config
from sim.interp import interp, interp1

to_jax = lambda x: jnp.array(x, dtype=jnp.float32)


# Constant 6x6 matrices
@dataclass
class ConstantMatrix:
    """A constant, frequency-independent ``6x6`` hydrodynamic matrix.

    Parameters
    ----------
    matrix : jax.Array
        The ``(6, 6)`` matrix.
    """

    matrix: jax.Array

    #: CSV file key inside ``config['hydrogen']['hydro_statics']['static_coeffs']``.
    _config_key: str = ""

    @classmethod
    def from_config(cls, config: Config) -> "ConstantMatrix":
        """Load the matrix from the CSV named in the configuration.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        ConstantMatrix
            The loaded matrix. The first CSV column is the row index and is
            dropped, leaving the ``6x6`` block.
        """
        file = config["hydrogen"]["hydro_statics"]["static_coeffs"][cls._config_key]
        df = pd.read_csv(config.hydro_path(file))
        return cls(matrix=to_jax(df.iloc[:, 1:]))


class InertiaMatrix(ConstantMatrix):
    """Rigid-body inertia (mass) matrix ``M`` [kg, kg·m²]."""

    _config_key = "inertia"


class HydrostaticStiffness(ConstantMatrix):
    """Hydrostatic (buoyancy) restoring stiffness matrix ``G``."""

    _config_key = "stiffness"


# Frequency-dependent 6x6 matrices
@dataclass
class FrequencyMatrix:
    """A ``6x6`` matrix defined on a grid of wave frequencies ``omega``.

    Parameters
    ----------
    omega : jax.Array
        Finite wave frequencies ``(n,)`` [rad/s] used for interpolation.
    values : jax.Array
        Matrix samples ``(n, 6, 6)`` aligned with ``omega``.
    inf_value : jax.Array
        The infinite-frequency limit ``(6, 6)`` (the ``omega -> inf`` block that
        the BEM solver appends), kept separate so it never enters interpolation.
    """

    omega: jax.Array
    values: jax.Array
    inf_value: jax.Array

    #: CSV file key inside ``config['hydrogen']['solver']['dynamic_coeffs']``.
    _config_key: str = ""

    @classmethod
    def from_config(cls, config: Config) -> "FrequencyMatrix":
        """Load the frequency-dependent matrix from its CSV.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        FrequencyMatrix
            Loaded matrix with the infinite-frequency block separated out.

        Notes
        -----
        CSV layout: the first two columns are ``(omega, radiating_dof)`` and the
        remaining six are the influenced-dof columns. Each frequency contributes
        six consecutive rows, so ``iloc[:, 2:]`` reshaped to ``(-1, 6, 6)`` gives
        one ``6x6`` block per frequency.
        """
        col = config["hydrogen"]["meta"]["column_map"]["omega"]
        file = config["hydrogen"]["solver"]["dynamic_coeffs"][cls._config_key]
        df = pd.read_csv(config.hydro_path(file))

        omega = df[col].unique().astype(np.float32)
        values = df.iloc[:, 2:].to_numpy(dtype=np.float32).reshape((omega.shape[0], 6, 6))

        finite = np.isfinite(omega)
        inf_value = values[~finite][-1] if (~finite).any() else values[-1]
        return cls(
            omega=to_jax(omega[finite]),
            values=to_jax(values[finite]),
            inf_value=to_jax(inf_value),
        )

    def __post_init__(self):
        # Build the linear interpolator once (over finite frequencies only).
        self._interp = interp1(self.omega, self.values.reshape(-1, 36), (6, 6))

    def __call__(self, omega: jax.Array) -> jax.Array:
        """Evaluate the matrix at one or more frequencies.

        Parameters
        ----------
        omega : jax.Array
            Query frequencies ``(m,)`` [rad/s].

        Returns
        -------
        jax.Array
            Interpolated matrices ``(m, 6, 6)``.
        """
        return self._interp(omega)


class AddedMass(FrequencyMatrix):
    """Frequency-dependent added-mass matrix ``A(omega)``."""

    _config_key = "added_mass_file"

    def infinite_frequency(self) -> jax.Array:
        """Return the infinite-frequency added mass ``A(inf)``.

        Returns
        -------
        jax.Array
            The ``(6, 6)`` limit used to form the constant total-mass matrix in
            the linearised (Fossen-style) equations of motion.
        """
        return self.inf_value


class RadiationDamping(FrequencyMatrix):
    """Frequency-dependent radiation-damping matrix ``B(omega)``."""

    _config_key = "damping_file"


# Frequency- and direction-dependent complex excitation force
@dataclass
class ExcitationForce:
    """Complex wave-excitation force transfer function ``F(omega, dir)``.

    Parameters
    ----------
    omega : jax.Array
        Wave frequencies ``(nw,)`` [rad/s].
    directions : jax.Array
        Wave directions ``(nd,)`` [rad].
    real, imag : jax.Array
        Real and imaginary parts of the force, each ``(nw, nd, 6)``.
    """

    omega: jax.Array
    directions: jax.Array
    real: jax.Array
    imag: jax.Array

    @classmethod
    def from_config(cls, config: Config) -> "ExcitationForce":
        """Load the excitation-force transfer function from its two CSVs.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        ExcitationForce
            Loaded transfer function.
        """
        cm = config["hydrogen"]["meta"]["column_map"]
        wcol, dcol = cm["omega"], cm["wave_direction"]
        dc = config["hydrogen"]["solver"]["dynamic_coeffs"]

        df_r = pd.read_csv(config.hydro_path(dc["fk_diff_force_file_real"]))
        df_c = pd.read_csv(config.hydro_path(dc["fk_diff_force_file_complex"]))
        assert (df_r[wcol] == df_c[wcol]).all() and (df_r[dcol] == df_c[dcol]).all()

        omega = df_r[wcol].unique().astype(np.float32)
        directions = df_r[dcol].unique().astype(np.float32)
        shape = (omega.shape[0], directions.shape[0], 6)
        real = df_r.iloc[:, 2:].to_numpy(dtype=np.float32).reshape(shape)
        imag = df_c.iloc[:, 2:].to_numpy(dtype=np.float32).reshape(shape)
        return cls(to_jax(omega), to_jax(directions), to_jax(real), to_jax(imag))

    def __post_init__(self):
        # Splitting real and imaginary part
        self._re = interp((self.omega, self.directions), self.real, (6,))
        self._im = interp((self.omega, self.directions), self.imag, (6,))

    def __call__(self, wdir: jax.Array) -> jax.Array:
        """Evaluate the complex force at ``(omega, dir)`` pairs.

        Parameters
        ----------
        wdir : jax.Array
            Query points ``(m, 2)`` of ``(omega, dir)``.

        Returns
        -------
        jax.Array
            Complex force vectors ``(m, 6)``.
        """
        return self._re(wdir) + self._im(wdir) * 1j
