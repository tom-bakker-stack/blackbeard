import os
import pandas as pd
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

from ruamel.yaml import YAML
from interp import interp1, interp
from plot import show_6x6, format_6x6, format_6x1, show_6x1

to_jax = lambda x: jnp.array(x, dtype=jnp.float32)

# Loading config
with open('config.yml') as f:
    CONFIG = YAML().load(f)

path_formatter = lambda x: os.path.join(CONFIG['resources'], CONFIG['hydrogen']['out'], x)
DC = CONFIG['hydrogen']['solver']['dynamic_coeffs']

# 1 - Loading Tables
# Inertia matrix
df_M = pd.read_csv(path_formatter(CONFIG['hydrogen']['hydro_statics']['static_coeffs']['inertia']))
# Buoyency matrix
df_G = pd.read_csv(path_formatter(CONFIG['hydrogen']['hydro_statics']['static_coeffs']['stiffness']))
# Added mass
df_A = pd.read_csv(path_formatter(DC['added_mass_file']))
# Radiation damping
df_B = pd.read_csv(path_formatter(DC['damping_file']))
# Real and complex forces
df_Fr = pd.read_csv(path_formatter(DC['fk_diff_force_file_real']))
df_Fc = pd.read_csv(path_formatter(DC['fk_diff_force_file_complex']))

# Ensuring consistency -> further improvement required 
assert (df_Fr['w'] == df_Fc['w']).all() and (df_Fr['dir'] == df_Fc['dir']).all()

# 2 - Extracting Interpolation parameters
# TODO this is not the best consistency
wA_mat, A_mat = df_A['w'].unique(), df_A.iloc[:, 2:].to_numpy(dtype=np.float32).reshape((-1, 6*6))
wB_mat, B_mat = df_B['w'].unique(), df_B.iloc[:, 2:].to_numpy(dtype=np.float32).reshape((-1, 6*6))
wf_mat, dirF_mat, Fr_mat, Fc_mat = df_Fr['w'].unique(), df_Fr['dir'].unique(), df_Fr.iloc[:, 2:].to_numpy(dtype=np.float32), df_Fc.iloc[:, 2:].to_numpy(dtype=np.float32)
F_mat = (Fr_mat + Fc_mat * 1j).reshape((wf_mat.shape[0], dirF_mat.shape[0], -1))

# 3 - Setting up Interpolation models
# Added mass
A = interp1(to_jax(wA_mat), to_jax(A_mat), (6,6))
# Radiation Damping
B = interp1(to_jax(wB_mat), to_jax(B_mat), (6,6))
# Force transfer function
F = interp((to_jax(wf_mat), to_jax(dirF_mat)), to_jax(F_mat), (6,))

# 4 - Parameters for interpolation
w = jnp.linspace(wA_mat.min(), wA_mat[:-1].max(), 1000, dtype=jnp.float32)

# 5 - Visualising results
# 5.1 - Added Mass
figA, axA = plt.subplots(6, 6)
show_6x6(figA, axA, w, A(w), False, 'b')
show_6x6(figA, axA, wA_mat, A_mat.reshape(-1, 6, 6), True, 'r')
format_6x6(figA, axA, 'Added Mass - A', 'Frequency [rad/s]', 'Added Mass [kg]', lambda x, y: f'A{x}{y}')

# 5.2 - Radiation Damping
figB, axB = plt.subplots(6, 6)
show_6x6(figB, axB, w, B(w), False, 'b')
show_6x6(figB, axB, wB_mat, B_mat.reshape(-1, 6, 6), True, 'r')
format_6x6(figB, axB, 'Radiation Dambing - B', 'Frequency [rad/s]', 'Damping [N s/m]', lambda x, y: f'B{x}{y}') # TODO ROTATIONAL HAS PROBABLY DIFFERENT UNIT

# 5.3 - Force Transfer Function
# 5.3.1 - Head Waves
figF, axF = plt.subplots(6)
show_6x1(figF, axF, wf_mat, F_mat[:, 0, :], True, 'r')
show_6x1(figF, axF, w, F(jnp.vstack([w, jnp.zeros_like(w)]).T), False)
format_6x1(figF, axF, 'Force Transfer Function in Head waves', 'Frequency [rad/s]', 'FTF [N]', lambda x: f'F{x}')



# 5.4 - Retardation Function
t = jnp.linspace(0, 20, 1000)

K11 = lambda t: 2/jnp.pi * jnp.trapezoid(B(w).reshape(-1, 6*6)[:, 0] * jnp.cos(t * w), w)



Ma = A_mat[-1].reshape(6, 6)

print(jnp.linalg.eig(0.5 * Ma @ Ma.T))




# plt.show()
# ... - Final Variables
# A(w)      : Added mass
# B(w)      : Radiation damping
# F(w, dir) : Force transfer function
# K(t)      : Retardation function