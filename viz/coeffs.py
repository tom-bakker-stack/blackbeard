from __future__ import annotations

import os
from typing import Optional

import jax.numpy as jnp
import matplotlib.pyplot as plt

from hydro.ship import Ship
from viz.plots import format_6x1, format_6x6, show_6x1, show_6x6

DOF_NAMES = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")


def plot_coefficients(
    ship: Ship,
    n_interp: int = 1000,
    show: bool = True,
    save_dir: Optional[str] = None,
) -> None:
    """Plot added mass, radiation damping and head-wave excitation force.

    Parameters
    ----------
    ship : Ship
        The vessel whose coefficients are plotted.
    n_interp : int, optional
        Number of points on the interpolated curves, by default ``1000``.
    show : bool, optional
        Whether to call ``plt.show()``, by default ``True``.
    save_dir : str, optional
        If given, save each figure as a PNG into this directory.
    """
    A, B, F = ship.A, ship.B, ship.F
    w = jnp.linspace(A.omega.min(), A.omega.max(), n_interp)

    # Added mass A(omega): interpolated lines + BEM sample scatter.
    figA, axA = plt.subplots(6, 6, figsize=(16, 12))
    show_6x6(figA, axA, w, A(w), False, "b")
    show_6x6(figA, axA, A.omega, A.values, True, "r")
    format_6x6(figA, axA, "Added Mass - A", "Frequency [rad/s]", "Added Mass [kg]",
               lambda i, j: f"{DOF_NAMES[i - 1]}-{DOF_NAMES[j - 1]}")

    # Radiation damping B(omega).
    figB, axB = plt.subplots(6, 6, figsize=(16, 12))
    show_6x6(figB, axB, w, B(w), False, "b")
    show_6x6(figB, axB, B.omega, B.values, True, "r")
    format_6x6(figB, axB, "Radiation Damping - B", "Frequency [rad/s]", "Damping [N s/m]",
               lambda i, j: f"{DOF_NAMES[i - 1]}-{DOF_NAMES[j - 1]}")

    # Excitation force transfer function in head waves (direction index 0).
    figF, axF = plt.subplots(6, figsize=(16, 10))
    head_mag = jnp.abs(F.real[:, 0, :] + F.imag[:, 0, :] * 1j)
    show_6x1(figF, axF, F.omega, head_mag, True, "r")
    line = jnp.abs(F(jnp.vstack([w, jnp.zeros_like(w)]).T))
    show_6x1(figF, axF, w, line, False)
    format_6x1(figF, axF, "Force Transfer Function in Head Waves",
               "Frequency [rad/s]", "FTF [N]", lambda i: DOF_NAMES[i - 1])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        figA.savefig(os.path.join(save_dir, "added_mass.png"), dpi=200)
        figB.savefig(os.path.join(save_dir, "damping.png"), dpi=200)
        figF.savefig(os.path.join(save_dir, "excitation_force.png"), dpi=200)
    if show:
        plt.show()
