from __future__ import annotations

import os
import jax
from dataclasses import dataclass
from typing import Optional

import jax.numpy as jnp
from tqdm import tqdm

from config import Config
from hydro.ship import Ship
from sim.damping import rayleigh_damping
from sim.dynamics import step
from sim.waves import WaveEnvironment

_DOF_NAMES = {1: "Surge", 2: "Sway", 3: "Heave", 4: "Roll", 5: "Pitch", 6: "Yaw"}


@dataclass
class Results:
    """Output of a simulation run.

    Parameters
    ----------
    t : jnp.ndarray
        Time vector ``(N,)`` [s].
    eta : jnp.ndarray
        Pose history ``(N, 6)``.
    v : jnp.ndarray
        Velocity history ``(N, 6)``.
    elevation : jnp.ndarray, optional
        Free-surface wave elevation ``(N,)`` [m] over the same time vector.
    """

    t: jnp.ndarray
    eta: jnp.ndarray
    v: jnp.ndarray
    elevation: Optional[jnp.ndarray] = None

    def save(self, out_dir: str) -> None:
        """Save the raw trajectories and figures to ``out_dir``.

        Parameters
        ----------
        out_dir : str
            Destination directory (created if missing).
        """
        import numpy as np
        from viz.plots import format_6x1, show_6x1
        import matplotlib.pyplot as plt
        os.makedirs(out_dir, exist_ok=True)

        np.savez(
            os.path.join(out_dir, "trajectory.npz"),
            t=np.asarray(self.t), eta=np.asarray(self.eta), v=np.asarray(self.v),
        )
        fmt = lambda x: _DOF_NAMES[x]
        for name, data, ylabel in (
            ("position", self.eta, "Displacement [m]"),
            ("velocity", self.v, "Velocity [m/s]"),
        ):
            fig, ax = plt.subplots(6, figsize=(16, 10))
            show_6x1(fig, ax, self.t, data, False)
            format_6x1(fig, ax, name.capitalize(), "time [s]", ylabel, fmt)
            fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300)
            plt.close(fig)

        # Wave elevation driving the run.
        if self.elevation is not None:
            fig, ax = plt.subplots(figsize=(16, 6))
            ax.plot(self.t, self.elevation)
            ax.set_title("Wave profile")
            ax.set_xlabel("time [s]")
            ax.set_ylabel("Displacement [m]")
            fig.savefig(os.path.join(out_dir, "waves.png"), dpi=300)
            plt.close(fig)


@dataclass
class Simulation:
    """A configured, runnable time-domain seakeeping simulation.

    Parameters
    ----------
    ship : Ship
        The vessel and its hydrodynamic coefficients.
    waves : WaveEnvironment
        The irregular-wave environment driving the ship.
    D : jnp.ndarray
        Constant ``(6, 6)`` damping matrix.
    dt : float
        Integration time step [s].
    t_end : float
        Simulation end time [s].
    eta0, v0 : jnp.ndarray
        Initial pose and velocity ``(6,)``.
    """

    ship: Ship
    waves: WaveEnvironment
    D: jnp.ndarray
    dt: float
    t_end: float
    eta0: jnp.ndarray
    v0: jnp.ndarray

    @classmethod
    def from_config(cls, config: Config) -> "Simulation":
        """Assemble a simulation entirely from the configuration file.

        Parameters
        ----------
        config : Config
            The project configuration.

        Returns
        -------
        Simulation
            A ready-to-run simulation.
        """
        # Hydro coefficients of ship
        ship = Ship.from_config(config)
        # Wave energy spectrum
        waves = WaveEnvironment.from_config(config)
        # Simulation parameters
        sim = config["simulation"]
        C1, C2 = float(sim["damping"]["C1"]), float(sim["damping"]["C2"])
        # Match the Rayleigh damping ratios across the wave frequency band.
        # waves.f is in Hz; rayleigh_damping expects rad/s
        D, _, _ = rayleigh_damping(
            C1, C2, 2 * jnp.pi * float(waves.f.min()), 2 * jnp.pi * float(waves.f.max()), ship.M_inf, ship.G.matrix
        )
        # Building simulation class
        return cls(
            ship=ship,
            waves=waves,
            D=D,
            dt=float(sim["time"]["dt"]),
            t_end=float(sim["time"]["t_end"]),
            eta0=jnp.array(sim["initial"]["eta"], dtype=jnp.float32),
            v0=jnp.array(sim["initial"]["v"], dtype=jnp.float32),
        )

    def run(self) -> Results:
        """Integrate the equations of motion over the configured horizon.

        Returns
        -------
        Results
            Time, pose and velocity histories.
        """
        # Hydrostatics
        M_inv, D, G = self.ship.M_inv, self.D, self.ship.G.matrix
        # Time array
        t = jnp.arange(0.0, self.t_end, self.dt)
        # Placholder for the historical states
        state = jnp.hstack((self.eta0, self.v0))
        # Initialise state
        history = [state]
        # Running Simulation
        for ts in tqdm(t[1:], desc="Simulating..."):
            # Current heading
            heading = float(history[-1][5])  # current yaw
            # Wave induced forces
            tau     = self.waves.tau(float(ts), self.ship.F, heading)
            assert jnp.isfinite(tau).any(), "NaN/Infinite value in tau!"
            # Euler step
            state   = step(history[-1][:6], history[-1][6:], M_inv, D, G, tau, self.dt)
            assert jnp.isfinite(state).any(), "NaN/Infinite value in state = [eta, v]"
            # Updating history
            history.append(state)
        # Stacking results
        results = jnp.vstack(history)
        return Results(
            t=t,
            eta=results[:, :6],
            v=results[:, 6:],
            elevation=self.waves.elevation(t),
        )
