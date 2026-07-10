# Blackbeard — Ship Hydrodynamics & Seakeeping

> A 6-DOF ship motion pipeline: from BEM hydrodynamic-coefficient extraction on a Wigley hull to a time-domain seakeeping simulation under irregular (JONSWAP) waves.

The whole pipeline is driven by a single `config.yml` and exposed through one command-line interface.
The hydrodynamic coefficients are extracted once with a boundary element method (BEM) solver and stored to disk.
The simulation then loads those coefficients and integrates the ship motion in the time domain under a stochastic sea state.

## Setup

```bash
conda env create -f environment.yaml
conda activate blackbeard
```

## Usage

```bash
python main.py --help          # list commands
python main.py show            # display the configured hull mesh
python main.py generate        # run the BEM solve -> writes coefficient CSVs
python main.py plot-coeffs     # plot added mass, damping and excitation force
python main.py simulate        # run the time-domain simulation -> results/
```

Every command reads `config.yml`.
The only flag is `--config`, which points at a different configuration file.

## Hull source

By default the pipeline builds a modified Wigley benchmark hull analytically (`hull.source: wigley`).
The Wigley hull is defined by a closed-form surface, so no proprietary CAD file or licensed coefficients are required and the whole pipeline is reproducible.
A CAD path (`hull.source: cad`) is also provided for local use with a supplied mesh.

## The model

The state of the ship is described by the 6-DOF pose and body velocity

$$
\eta = \begin{bmatrix} x & y & z & \phi & \theta & \psi \end{bmatrix}^{\top}, \qquad
v = \dot{\eta},
$$

where the six degrees of freedom are surge, sway, heave, roll, pitch and yaw.

### Equations of motion

A deliberately simplified, linearised seakeeping model is used, not a full nonlinear time-domain solver.
The motion is integrated about the mean position with a constant mass matrix

$$
M_\infty \, \dot{v} = \tau(t) - D\,v - G\,\eta, \qquad \dot{\eta} = v,
$$

where $M_\infty$ is the total mass matrix, $D$ the damping matrix, $G$ the hydrostatic restoring stiffness and $\tau(t)$ the generalised wave load.
The added mass is taken at the infinite-frequency limit, so the total mass matrix is constant,

$$
M_\infty = M + A(\infty).
$$

The fluid-memory (radiation-retardation) term is intentionally omitted.
The Cummins convolution $\int_0^t K(t-s)\,v(s)\,\mathrm{d}s$ is expensive to evaluate at every step and dominates the runtime, so its effect is instead approximated by a constant Rayleigh damping matrix.
This "constant $A(\infty)$ plus linear damping" form is the standard simplification of the Cummins equation when the memory term is dropped; it captures the dominant linear seakeeping response at a fraction of the cost.

### Structural damping

The BEM solve provides frequency-dependent radiation damping $B(\omega)$, but the simplified model uses a single constant damping matrix.
Classical Rayleigh (proportional) damping is used,

$$
D = \mu\,M_\infty + \lambda\,G.
$$

The two coefficients $\mu$ and $\lambda$ are chosen so that the modal damping ratio equals $\zeta_1$ at $\omega_1$ and $\zeta_2$ at $\omega_2$,

$$
\frac{1}{2}
\begin{bmatrix} \omega_1 & 1/\omega_1 \\ \omega_2 & 1/\omega_2 \end{bmatrix}
\begin{bmatrix} \mu \\ \lambda \end{bmatrix}
=
\begin{bmatrix} \zeta_1 \\ \zeta_2 \end{bmatrix}.
$$

The target ratios $\zeta_1, \zeta_2$ are set in `config.yml` as `C1` and `C2`; the anchor frequencies are the wave band edges.
Values around $0.05$ give roughly $5\%$ of critical damping on the heave, roll and pitch modes, which is a realistic light-damping value for ship motions.

### Time integration

The equations of motion are advanced with a semi-implicit (symplectic) Euler step, implemented in `sim/dynamics.py`.
The velocity is updated first, and the pose is then advanced with the new velocity,

$$
v_{n+1} = v_n + \Delta t \, M_\infty^{-1}\!\left(\tau_n - D\,v_n - G\,\eta_n\right), \qquad
\eta_{n+1} = \eta_n + \Delta t \, v_{n+1}.
$$

Explicit (forward) Euler is unconditionally unstable for the oscillatory restoring terms and blows the simulation up for the high natural frequencies of a small model hull.
The semi-implicit scheme stays bounded under the same time step.

## Waves

### Spectrum

An irregular sea state is built from a JONSWAP energy density spectrum,

$$
S(f) = \frac{\alpha g^2}{16\pi^4} \, f^{-5}
\exp\!\left[-\frac{5}{4}\left(\frac{f}{f_m}\right)^{-4}\right]
\gamma^{\,\exp\!\left[-\dfrac{(f/f_m - 1)^2}{2\sigma^2}\right]},
$$

with peak frequency $f_m = 1/T_p$, peak-enhancement factor $\gamma = 3.3$, and spectral width $\sigma = 0.07$ for $f \le f_m$ and $\sigma = 0.09$ otherwise.
The spectrum is implemented in `sim/waves.py`.

### Irregular sea realisation

The spectrum is discretised into $N$ harmonic components.
The free-surface elevation of a single realisation is

$$
\zeta(t) = \sum_{k=1}^{N} A_k \cos(\omega_k t + \epsilon_k), \qquad
A_k = \sqrt{2\,S(f_k)\,\Delta f},
$$

where $\omega_k = 2\pi f_k$, the phases $\epsilon_k$ are drawn uniformly on $[0, 2\pi)$, and $\Delta f$ is the component spacing.
The spectrum is rescaled so that the realised significant wave height matches the configured $H_s$,

$$
H_s = 4\sqrt{m_0}, \qquad m_0 = \sum_{k=1}^{N} S(f_k)\,\Delta f.
$$

### Wave loads

Each harmonic component drives the ship through the complex excitation-force transfer function $F(\omega, \theta)$ obtained from the BEM solve.
The generalised wave load on degree of freedom $j$ is

$$
\tau_j(t) = \sum_{k=1}^{N} \left| F_j(\omega_k, \theta_k) \right| A_k
\cos\!\left(\omega_k t + \arg F_j(\omega_k, \theta_k) + \epsilon_k\right),
$$

where $\theta_k$ is the wave heading relative to the current yaw of the ship.

### Model scale

The hull follows the Journée (1992) modified Wigley benchmark, so the ship is at model scale.
The wave parameters ($H_s$, $T_p$, frequency band) are set at model scale in `config.yml` under `simulation.waves`, so the wave band sits near the model's natural frequencies rather than far below them.

## Hull configuration

The hull dimensions and centre of gravity are configured under `hull.wigley` in `config.yml`: the breadth `B`, length `L`, draft `d` and the centre of gravity `com`.
The centre of gravity must be low enough for the hull to be statically stable in roll; if it is placed too high the roll mode becomes unstable and the simulation diverges.

## Project structure

```
blackbeard/
  config.py            # typed access to config.yml
  hull/                # hull construction (Wigley + CAD) and free-surface lid
  hydro/               # BEM solver, coefficient post-processing, and
                       #   the coefficient classes (M, G, A, B, F) + Ship
  sim/                 # waves (JONSWAP), damping, dynamics, Simulation
  viz/                 # mesh viewer + coefficient/result plots
  cli.py               # Click CLI: show / generate / simulate / plot-coeffs
main.py                # thin entry point -> blackbeard.cli
config.yml             # all parameters
```

## Pipeline

```
config.yml
   ├─ show ──────► build hull ─────────────────────► mesh viewer
   ├─ generate ─► build hull ─► BEM solve ─► process ─► A/B/F/M/G .csv
   ├─ plot-coeffs ─────────────► Ship ─────────────► coefficient plots
   └─ simulate ─► Ship + WaveEnvironment ─► run() ─► trajectory + plots
```

## References

1. T. I. Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*, Wiley, 2011 — linear seakeeping and the infinite-frequency added-mass model.
2. J. M. J. Journée & W. W. Massie, *Offshore Hydromechanics*, TU Delft, 2001 — linear seakeeping and the JONSWAP spectrum.
3. T. Perez & T. I. Fossen, "Joint Identification of Infinite-Frequency Added Mass and Fluid-Memory Models of Marine Structures," 2008 — on the fluid-memory term this model omits.