from __future__ import annotations

import capytaine as cpt


def show_body(body: cpt.FloatingBody) -> None:
    """Display a floating body's mesh in an interactive viewer.

    Parameters
    ----------
    body : capytaine.FloatingBody
        The body to display.

    Notes
    -----
    Uses Capytaine's VTK viewer when available and falls back to the matplotlib
    renderer otherwise (e.g. on headless machines without VTK display support).
    """
    try:
        body.show()
    except Exception:
        body.show_matplotlib()
