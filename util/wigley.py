import numpy as np
import capytaine as cpt

from scipy.spatial import Delaunay
from dataclasses import dataclass

def generate_wigley_hull(
    B: float, 
    L: float,
    d: float,
    c1: float,
    c2: float,
    c3: float,
    l_res: int,
    c_res: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate mesh for modified Wigley hull.

    Parameters
    ----------
    B : float
        Breadth [m]
    L : float
        Length [m]
    d : float
        Depth [m]
    c1 : float
        First hull shape coefficient
    c2 : float
        Second hull shape coefficient
    c3 : float
        Third hull shape coefficient
    l_res : int
        Longitudinal resolution (number of divisions along the length).
    c_res : int
        Cross-sectional resolution (number of divisions across the beam).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (x coordinates, y coordinates, z coordinates)
    """
    # Creating mesh grid from params
    xi, zeta = np.meshgrid(
        np.linspace(-1, 1, l_res),  # xi range
        np.linspace(0, 1, c_res)    # zeta range
    )
    # Computing wigley hull
    eta = -(
        (1 - zeta**2) * (1 - xi**2) * (1 + c1 * xi**2 + c2 * xi**4) +
        c3 * zeta**2 * (1 - zeta**8) * (1. - xi**2)**4
    )
    # Stretching to match B, L and d parameters
    return (xi * L/2, eta * B / 2, zeta * d)

def generate_quad_mesh(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
    """
    From mesh coordinates generated, we can create the quad mesh

    Parameters
    ----------
    x : np.ndarray
        The 2D array containing x coordinates of the mesh
    y : np.ndarray
        The 2D array containing y coordinates of the mesh
    z : np.ndarray
        The 2D array containing z coordinates of the mesh

    Returns
    -------
    tuple[int, int, np.ndarray, np.ndarray]
        (number of nodes, number of panels, node coordintes(x, y, z), panels (n_1, n_2, n_3, n_4)
    """
    assert x.shape == y.shape == z.shape # Ensuring dimensions match
    # Getting the nodes
    N = np.vstack((x.flatten(), y.flatten(), z.flatten())).T # Node coordinates
    # Getting the panels
    P = np.lib.stride_tricks.sliding_window_view(np.arange(0, N.shape[0]).reshape(x.shape), (2, 2)).reshape(-1, 4) # panels
    # Flipping columns to draw in correct order
    P = P[:, [2, 3, 1, 0]]
    return (N.shape[0], P.shape[0], -N, P)

def generate_lid_mesh(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
    """
    From mesh coordinates generated, we can generate the lid using triangular meshes

    Parameters
    ----------
    x : np.ndarray
        The 2D array containing x coordinates of the mesh
    y : np.ndarray
        The 2D array containing y coordinates of the mesh
    z : np.ndarray
        The 2D array containing z coordinates of the mesh

    Returns
    -------
    tuple[int, int, np.ndarray, np.ndarray]
        (number of nodes, number of triangles, node coordintes(x, y, z), triangles (n_1, n_2, n_3)
    """
    assert x.shape == y.shape == z.shape # Ensuring dimensions match
    # Extracting surface coordinates
    surf = z == 0
    # Creating surface points matrix
    points = np.vstack((x[surf].flatten(), y[surf].flatten(), z[surf].flatten())).T
    points = points[np.argsort(points[:, 0])]
    # At the x positions we will connect tghe mesh
    x_nots = points[1:-1, 0]
    x_nots = np.vstack((x_nots, np.zeros_like(x_nots), np.zeros_like(x_nots))).T
    # merging both set of point
    N = np.zeros((points.shape[0] + x_nots.shape[0], 3))
    # Endpoints 
    N[0] = points[0]
    N[-1] = points[-1]
    # Midpoints
    N[1:-2:2] = x_nots
    N[2:-1:2] = points[1:-1]
    # Similar trick
    P = np.lib.stride_tricks.sliding_window_view(np.arange(N.shape[0]), 4, writeable=True).reshape(-1, 4)[1::2] # panels
    # Flipping columns to draw in correct order
    P = np.vstack(
        [
            [0, 1, 2, 2], # first triangle
            P,
            [N.shape[0]-3, N.shape[0]-2, N.shape[0]-1, N.shape[0]-1] # second triangle
        ]
    )
    P[1:-1] = P[1:-1, [2, 3, 1, 0]]
    return (N.shape[0], P.shape[0], -N, P)

@dataclass
class ModifiedWigleyHull:
    """
    Wrapper around modified Wigley hull parameters, mainly used for mesh generation required for capytaine analysis.

    Returns
    -------
    ModifiedWigleyHull
        struct containing Wigley hull params
    """
    B: float    # Breadth [m]
    L: float    # Length [m]
    d: float    # Depth [m], submerged body
    c1: float   # First hull shape coefficient 0 <= c1 <= 1
    c2: float   # Second hull shape coefficient 0 <= c2 <= 1
    c3: float   # Third hull shape coefficient 0 <= c3 <= 1
    
    def generate_body(self, l_res: int, c_res: int, com: np.ndarray) -> cpt.FloatingBody:
        """
        Given the ModifiedWigleyHull struct create a mesh based on the longitudal and cross section resolution

        Parameters
        ----------
        l_res : int
            Longitudinal resolution (number of divisions along the length).
        c_res : int
            Cross-sectional resolution (number of divisions across the beam).
        com : ndarray
            The center of mass as a trituple (x, y, z)

        Returns
        -------
        cpt.FloatingBody
            Symmetric floating body compatible with capytaine solvers
        """
        # coordinates of mesh
        (x, y, z) = generate_wigley_hull(self.B, self.L, self.d, self.c1, self.c2, self.c3, l_res, c_res)
        # quad interpolation of hull mesh
        (_, _, N_h, P) = generate_quad_mesh(x, y, z)
        # triangular interpolation of hull lid
        (_, _, N_l, T) = generate_lid_mesh(x, y, z)
        # Symmetric body so we only need half the hull
        hull_mesh = cpt.ReflectionSymmetricMesh(cpt.Mesh(vertices=N_h, faces=P), plane=cpt.xOz_Plane)
        lid_mesh = cpt.ReflectionSymmetricMesh(cpt.Mesh(vertices=N_l, faces=T), plane=cpt.xOz_Plane)
        # Returning the mirrored mesh
        return cpt.FloatingBody(
            mesh=hull_mesh,
            lid_mesh=lid_mesh,
            center_of_mass=com,
            dofs = cpt.rigid_body_dofs(rotation_center=com),
            name="Modified Wigley Hull",
        )