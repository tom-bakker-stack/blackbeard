import capytaine as cpt
import numpy as np


def generate_lid(body: cpt.FloatingBody) -> cpt.FloatingBody:
    # Extraction of vertices
    vertices = np.array(body.mesh.vertices).round(5)
    # Extracting upper bound
    top_layer = np.isclose(vertices[:, -1], vertices[:, -1].max(), atol=0.001)
    # Extracting coordinates
    x, y, z = vertices[top_layer].T
    # Ordering such that we can generate the lid
    cx, cy = x.mean(), y.mean()
    theta = np.arctan2(y - cy, x - cx)
    order = np.argsort(theta)
    # Center node is given by cx, cy and our common z value
    c = np.array((cx, cy, z[0]))
    # Creating our nodes
    nodes = np.vstack([c, np.column_stack((x[order], y[order], z[order]))])
    # Creating squares/triangles, capytaine takes squares so format [x, y, z, z]
    n = x.shape[0]
    # Creating edges
    edges = np.array(
        [[0, i, i + 1, i + 1] for i in range(1, n)] + # nodes around centroi 
        [[0, n, 1, 1]] # Centroid
    )
    # Constructing lid mesh
    body.lid_mesh = cpt.Mesh(vertices=nodes, faces=edges)
    return body