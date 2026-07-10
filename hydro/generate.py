from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from hull.build import build_body
from hydro.solver import PotentialFlowProblem


def generate_coefficients(config: Config) -> None:
    """Build the hull, solve the BEM problem and write all coefficient CSVs.

    Parameters
    ----------
    config : Config
        The project configuration.

    Returns
    -------
    None
        Writes ``M``, ``G``, ``A``, ``B``, ``F_real`` and ``F_complex`` CSVs to
        the configured output folder.
    """
    # Configuration params for building hydrodynamic dataset
    hydro = config["hydrogen"]
    body = build_body(config)

    # Hydrostatics: inertia (M) and restoring stiffness (G).
    statics = body.compute_hydrostatics(
        rho=hydro["hydro_statics"]["rho"], g=hydro["hydro_statics"]["g"]
    )
    # Hydrostatics
    M: pd.DataFrame = statics["inertia_matrix"].to_pandas()
    G: pd.DataFrame = statics["hydrostatic_stiffness"].to_pandas()
    coeffs = hydro["hydro_statics"]["static_coeffs"]
    M.to_csv(config.hydro_path(coeffs["inertia"]))
    G.to_csv(config.hydro_path(coeffs["stiffness"]))

    # Radiation + diffraction BEM solve.
    solver = hydro["solver"]
    problem = PotentialFlowProblem(
        # Body mesh of the ship
        body=body,
        # Wave frequencies
        omega=np.linspace(
            solver["frequencies"]["min"],
            solver["frequencies"]["max"],
            solver["frequencies"]["steps"],
        ),
        # Wave directions
        wave_directions=np.deg2rad(np.linspace(
            solver["directions"]["min"],
            solver["directions"]["max"],
            solver["directions"]["steps"],
        )),
        # Different depths have different forces applied
        water_depth=np.inf,
        # Water density
        rho=hydro["hydro_statics"]["rho"],
        # Multiprocessing possible in generating dataset
        n_jobs=solver["runtime"]["threads"],
    ).build().solve()
    # Writing coefficients to CSV files.
    dc = solver["dynamic_coeffs"]
    problem.save(
        config.hydro_path(dc["added_mass_file"]),
        config.hydro_path(dc["damping_file"]),
        config.hydro_path(dc["fk_diff_force_file_real"]),
        config.hydro_path(dc["fk_diff_force_file_complex"]),
        hydro["meta"]["column_map"],
        hydro["meta"]["dof_map"],
    )
