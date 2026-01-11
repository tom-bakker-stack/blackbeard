from dataclasses import dataclass, field

from typing import Callable
import jax
import jax.numpy as jnp

from tqdm import tqdm

from load import *

def rayleigh_damping(C1: float, C2: float, w1: float, w2: float, M: jax.Array, G: jax.Array) -> tuple[jax.Array, float, float]:
    # w1, w2 in [rad/s]
    # https://www.simscale.com/knowledge-base/rayleigh-damping-coefficients/
    # https://www.orcina.com/webhelp/OrcaFlex/Content/html/Rayleighdamping,Guidance.htm
    mu, lmbda = jnp.linalg.solve(
        jnp.array([
            [w1, 1/w1],
            [w2, 1/w2]
        ], dtype=jnp.float32)/2,
        jnp.array([C1, C2], dtype=jnp.float32)
    )
    return mu * M + lmbda * G, mu, lmbda

def jonswap(f: jax.Array, fm: float, alpha: float = 0.0081, g: float = 9.81, gamma: float = 3.3, s1: float = 0.07, s2: float = 0.09):
    s = jnp.where(f <= fm, s1, s2)
    fdfm = f / fm
    return ((alpha * g**2) / (16 * jnp.pi**4)) * f**(-5) * jnp.exp(-(5/4) * (fdfm)**(-4)) * gamma ** jnp.exp(-(fdfm - 1)**2 / (2 * s**2))

def step(eta: jax.Array, v: jax.Array, M_inv: jax.Array, D: jax.Array, G: jax.Array, tau: jax.Array, dt: float) -> jax.Array:
    assert eta.shape == v.shape == tau.shape == (6,)
    assert M_inv.shape == D.shape == G.shape == (6,6)
    return jnp.hstack([
        eta + dt * v,
        v + dt * M_inv @ (tau - D @ v - G @ eta) 
    ])

def compute_tau_wave(
        t: float, 
        w: jax.Array, 
        dir: jax.Array,
        A: jax.Array,
        eps: jax.Array,
        F: Callable[[jax.Array], jax.Array],
    ) -> jax.Array:
    # Computing force transfer function for frequencies and directions
    FTF = F(jnp.vstack((w, dir)).T).T
    # Computing tau waves given our force transfer function
    return jnp.sum(
        jnp.abs(FTF) * A * jnp.cos(w * t + jnp.angle(FTF) + eps), axis=1
    )

### Parameters
## Environment - Waves
Hs = 2.512497
tp = 8.533334
fm = 1/tp
components = 100
f = jnp.linspace(0.07, 0.3, components) # Manual tuning

## Ship parameters
# Mass
M = to_jax(df_M.iloc[:, 1:]) + to_jax(df_A.iloc[-6:, 2:])

M_inv = jnp.linalg.inv(M)
# Buoyency
G = to_jax(df_G.iloc[:, 1:])

# Damping - Rayleigh 
D, _, _ = rayleigh_damping(1, 1, float(f.min()), float(f.max()), M, G)

## Simulation parameters
# Initial position and velocity
eta = jnp.zeros((6,), dtype=jnp.float32)             # [m, m, m, rad, rad, rad]
v = jnp.array([0, 0, 0, 0, 0, 0], dtype=jnp.float32) # [m, m, m, rad, rad, rad+ / s
state = jnp.hstack((eta, v))
# Time settings
dt = 0.1
t = jnp.arange(-dt, 2000, dt)

## Messy needs cleanup
# Step function: [eta, v] -> [v, dv]
nxt = lambda x, tau: step(x[:6], x[6:],  M_inv, D, G, tau, dt)
# setting up
state = jnp.hstack((eta, v))
simulation = [state]

## Waves
key = jax.random.PRNGKey(0)
k1, k2, k3 = jax.random.split(key, 3)
# Waves
S = jonswap(f, fm) # Jonswap in hz
wk = f * jnp.pi * 2 # Conversion Hz to rad/s
dw = w[1] - w[0]
# Random directions
dir = jax.random.uniform(k2, shape=(components,)) * jnp.pi * 2
# Random phases
ek = jax.random.uniform(k3, shape=(components,)) * jnp.pi * 2
# Amplitudes
Ak = jnp.sqrt(2*S*dw)

waves = jax.vmap(lambda t: jnp.sum(Ak * jnp.cos(t * wk + ek)))

figw = plt.figure(figsize=(16, 10))
axw = figw.add_subplot(1, 1, 1)
axw.plot(t, waves(t))
axw.set_title("Wave profile")
axw.set_xlabel("time [s]")
axw.set_ylabel("Displacement [m]")
figw.savefig("simulation/results/waves.png", dpi=300)


## Running simulation
# Function to compute wave impact
tau = lambda t, dir: compute_tau_wave(
    t,
    wk,
    dir,
    Ak,
    ek,
    F
)

for ts in tqdm(t[1:], desc="Simulating..."):
    tau_w1 = tau(ts, jnp.abs(dir - simulation[-1][5] - jnp.pi))
    simulation.append(nxt(simulation[-1], tau_w1))

## Visualising results
# Extracting positions and velocity
results = jnp.vstack(simulation)
eta, v = results[:, :6], results[:, 6:]
# For plots this naming
formatter = lambda x: {1: "Surge",2: "Sway",3: "Heave",4: "Roll",5: "Pitch",6: "Yaw"}[x]
# Position
figEta, axEta = plt.subplots(6, figsize=(16, 10))
show_6x1(figEta, axEta, t, eta, False)
# Plotting wave
format_6x1(figEta, axEta, 'Position - Eta', 'time [s]', 'Displacement [m]', formatter)
figEta.savefig("simulation/results/position.png", dpi=300)
# Velocity
figv, axv = plt.subplots(6, figsize=(16, 10))
show_6x1(figv, axv, t, v, False)
format_6x1(figv, axv, 'Velocity - v', 'time [s]', 'Velocity [m/s]', formatter)
figv.savefig("simulation/results/velocity.png", dpi=300)

plt.show()