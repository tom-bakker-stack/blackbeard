import os

import capytaine as cpt
import pandas as pd
import numpy as np

from ruamel.yaml import YAML
from hydrogen.potential_flow_solver import PotentialFlowProblem
from hydrogen.generate_lid_mesh import generate_lid

# Loading config
with open('config.yml') as f:
    CONFIG = YAML().load(f)

# 1 - Loading CAD model
# IO setup
file = os.path.join(CONFIG['resources'], CONFIG['cad']['ship_model'])
extension = file.split('.')[-1]
# Loading mesh
mesh = cpt.load_mesh(file, extension)
# Scaling model
mesh.vertices[:] *= CONFIG['cad']['scale']
# Center of mass
com = CONFIG['cad']['origins']['W']
# Translation of ship in heave direction
mesh = mesh.translate_z(0.05)
# Building body from mesh
body: cpt.FloatingBody = cpt.FloatingBody(
    mesh=mesh,
    center_of_mass=com,
).immersed_part()

body = generate_lid(body)
# Ensuring all dofs are correctly added
body.add_all_rigid_body_dofs()

# 2 - Computing static coefficients
statics = body.compute_hydrostatics(rho=CONFIG['hydrogen']['hydro_statics']['rho'], g=CONFIG['hydrogen']['hydro_statics']['g'])
path_formatter = lambda x: os.path.join(CONFIG['resources'], CONFIG['hydrogen']['out'], x)
# Inertia matrix
M: pd.DataFrame = statics['inertia_matrix'].to_pandas()
# Buoyency matrix
G: pd.DataFrame = statics['hydrostatic_stiffness'].to_pandas()
# Writing dataframes to specified folder
M.to_csv((path_formatter(CONFIG['hydrogen']['hydro_statics']['static_coeffs']['inertia'])))
G.to_csv((path_formatter(CONFIG['hydrogen']['hydro_statics']['static_coeffs']['stiffness'])))

# 3 - Building problem
problem = PotentialFlowProblem(
    body=body,
    omega = np.linspace(
        CONFIG['hydrogen']['solver']['frequencies']['min'],
        CONFIG['hydrogen']['solver']['frequencies']['max'],
        CONFIG['hydrogen']['solver']['frequencies']['steps'],
    ),
    wave_directions = np.deg2rad(
        np.linspace(
        CONFIG['hydrogen']['solver']['directions']['min'],
        CONFIG['hydrogen']['solver']['directions']['max'],
        CONFIG['hydrogen']['solver']['directions']['steps'],
    )),
    water_depth = np.inf,
    rho = CONFIG['hydrogen']['hydro_statics']['rho'],
    n_jobs = CONFIG['hydrogen']['solver']['runtime']['threads']
).build()

# 4 - Solving problem
problem = problem.solve()

# 5 - Saving problem output
DC = CONFIG['hydrogen']['solver']['dynamic_coeffs']
paths = [DC['added_mass_file'], DC['damping_file'], DC['fk_diff_force_file_real'], DC['fk_diff_force_file_complex']]
problem.save(
    *(path_formatter(i) for i in paths),
    CONFIG['hydrogen']['meta']['column_map'], # type: ignore
    CONFIG['hydrogen']['meta']['dof_map'], # type: ignore
)