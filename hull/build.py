from __future__ import annotations

import numpy as np
import capytaine as cpt

from config import Config
from hull.cad import build_cad_body
from hull.wigley import ModifiedWigleyHull


def build_wigley_body(config: Config) -> cpt.FloatingBody:
    """Build a shareable modified-Wigley benchmark hull from config parameters.

    Parameters
    ----------
    config : Config
        The project configuration (``config['hull']['wigley']``).

    Returns
    -------
    capytaine.FloatingBody
        Body with hull mesh, free-surface lid and the 6 rigid-body dofs.
    """
    w = config["hull"]["wigley"]
    com = np.array(w["com"], dtype=float)
    hull = ModifiedWigleyHull(
        B=float(w["B"]), L=float(w["L"]), d=float(w["d"]),
        c1=float(w["c1"]), c2=float(w["c2"]), c3=float(w["c3"]),
    )
    return hull.generate_body(l_res=int(w["l_res"]), c_res=int(w["c_res"]), com=com)


def build_body(config: Config) -> cpt.FloatingBody:
    """Build the floating body selected by ``config['hull']['source']``.

    Parameters
    ----------
    config : Config
        The project configuration.

    Returns
    -------
    capytaine.FloatingBody
        The constructed body.

    Raises
    ------
    ValueError
        If the configured hull source is neither ``'wigley'`` nor ``'cad'``.
    """
    source = str(config["hull"]["source"]).lower()
    if source == "wigley":
        return build_wigley_body(config)
    if source == "cad":
        return build_cad_body(config)
    raise ValueError(f"Unknown hull source '{source}'. Use 'wigley' or 'cad'.")
