from __future__ import annotations

import os

import capytaine as cpt

from config import Config
from hull.lid import generate_lid


def build_cad_body(config: Config) -> cpt.FloatingBody:
    """Build a Capytaine body from the CAD mesh referenced in ``config['cad']``.

    Parameters
    ----------
    config : Config
        The project configuration.

    Returns
    -------
    capytaine.FloatingBody
        Immersed body with a free-surface lid and the 6 rigid-body dofs.

    Notes
    -----
    The CAD hull and its resulting coefficients are not redistributable; this
    path is for local use only. The default, shareable path is the Wigley hull.
    """
    file = os.path.join(config["resources"], config["cad"]["ship_model"])
    extension = file.split(".")[-1]
    mesh = cpt.load_mesh(file, extension)
    mesh.vertices[:] *= config["cad"]["scale"]
    com = config["cad"]["origins"]["W"]
    mesh = mesh.translate_z(0.05)
    body = cpt.FloatingBody(mesh=mesh, center_of_mass=com).immersed_part()
    body = generate_lid(body)
    body.add_all_rigid_body_dofs()
    return body
