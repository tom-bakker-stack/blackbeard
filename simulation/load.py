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

Fr_mat = Fr_mat.reshape((wf_mat.shape[0], dirF_mat.shape[0], -1))
Fc_mat = Fc_mat.reshape((wf_mat.shape[0], dirF_mat.shape[0], -1))


# 3 - Setting up Interpolation models
# Added mass
A = interp1(to_jax(wA_mat), to_jax(A_mat), (6,6))
# Radiation Damping
B = interp1(to_jax(wB_mat), to_jax(B_mat), (6,6))
# Force transfer function
Fr = interp((to_jax(wf_mat), to_jax(dirF_mat)), to_jax(Fr_mat), (6,))
Fc = interp((to_jax(wf_mat), to_jax(dirF_mat)), to_jax(Fc_mat), (6,))
F = lambda x: Fr(x) + Fc(x) * 1j

# 4 - Parameters for interpolation
w = jnp.linspace(wA_mat.min(), wA_mat[:-1].max(), 1000, dtype=jnp.float32)

# 5 - Visualising results
if True:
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
    show_6x1(figF, axF, wf_mat, jnp.abs(Fr_mat[:, 0, :] + Fc_mat[:, 0, :] * 1j), True, 'r')
    show_6x1(figF, axF, w, jnp.abs(F(jnp.vstack([w, jnp.zeros_like(w)]).T)), False)
    format_6x1(figF, axF, 'Force Transfer Function in Head waves', 'Frequency [rad/s]', 'FTF [N]', lambda x: f'F{x}')
    plt.show()
# 5.4 - Retardation Function
t = jnp.linspace(0, 20, 1000)

# Build full 6x6 K(t) for all t
def K_t_vectorized(B, t, w):
    # B[..., None, :, :] -> shape (Nw, 1, 6, 6)
    # t[None, :, None, None] -> shape (1, Nt, 1, 1)
    cos_term = jnp.cos(t[None, :, None, None] * w[:, None, None, None])
    
    integrand = B[:, None, :, :] * cos_term  # shape (Nw, Nt, 6, 6)
    
    K = 2 / jnp.pi * jnp.trapezoid(integrand, w, axis=0)  # trapz over w -> shape (Nt, 6, 6)
    
    return K


K = K_t_vectorized(B(w), t, w)

from jax import random
# Random velocity matrix v (N x 6)
v = random.normal(random.key(42), (10, 6))

# Cummins convolution (discrete)
def cummins_convolution(K, v, dt):
    N = v.shape[0]
    Nt = K.shape[0]

    # Pad v with zeros at the start
    v_padded = jnp.pad(v, ((Nt-1,0),(0,0)))  # (N+Nt-1,6)

    def R_n(n):
        v_slice = v_padded[n:n+Nt][::-1]      # reversed for causal convolution
        return jnp.tensordot(K[:Nt], v_slice, axes=([1,0],[1,0])) * dt  # shape (6,)

    R = jnp.vstack([R_n(n) for n in range(N)])  # (N,6)
    return R

# Compute convolution
# R = cummins_convolution(K, v, t[1])

# print("R shape:", R.shape)


# plt.show()
# ... - Final Variables
# A(w)      : Added mass
# B(w)      : Radiation damping
# F(w, dir) : Force transfer function
# K(t)      : Retardation function

