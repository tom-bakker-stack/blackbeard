from dataclasses import dataclass, field

from typing import Any, Optional
import pandas as pd
import numpy as np
import capytaine as cpt
from capytaine.io.xarray import separate_complex_values
from xarray import Dataset
from hydrogen.process_hydrodata import process

# Latest setup of BEM solver capyatine
# Default in Capytaine 2.3
gf = cpt.Delhommeau(tabulation_nr=676, tabulation_rmax=100,
                    tabulation_nz=372, tabulation_zmin=-251,
                    tabulation_nb_integration_points=1001,
                    tabulation_grid_shape="scaled_nemoh3",
                    finite_depth_method="newer",
                    finite_depth_prony_decomposition_method="python",
                    gf_singularities="low_freq")

@dataclass
class PotentialFlowProblem:
    body: cpt.FloatingBody              # Body for which to solve the problem
    omega: np.ndarray                   # Wave frequencies to solve for [rad/s]
    wave_directions: np.ndarray         # Wave directions to solve for [rad]
    water_depth: float                  # Depth of the water [m]
    g: float = field(default=9.81)      # gravitational constant [m/s2]
    rho: float = field(default=1025)    # water density [kg/m3]
    n_jobs: int = field(default= -1)    # Number of processors to use


    def __post_init__(self):
        self.rad_p: Optional[list[cpt.RadiationProblem]]       = None # Radiation problems
        self.diff_p: Optional[list[cpt.DiffractionProblem]]    = None # Diffraction problems
        self.results: Optional[list[Any]]                      = None # Stores the results of the solver
        self.dataset: Optional[Dataset]                        = None # Xarray Dataset format
        self.df: Optional[pd.DataFrame]                        = None # Dataframe format
        self.omega                                             = np.array((*self.omega, np.inf)) # Adding infinte frequency to our problem space

    def build(self) -> 'PotentialFlowProblem':
        """
        Initialising all required radiation and diffraction problems, these can be solved by calling solve method.

        Returns
        -------
        PotentialFlowProblem
            the initialised/build object
        """
        # Setting up radiation problems
        self.rad_p = [
            self.setup_radiation_problem(w, r) # create a problem
            for w in self.omega             # For all wave frequencies
            for r in self.body.dofs         # For all degrees of freedom
        ]
        
        # Setting up diffraction problems
        self.diff_p = [
            self.setup_diffraction_problem(w, b) # create a problem
            for w in self.omega             # For all wave frequencies
            for b in self.wave_directions   # For all wave directions
        ]
        return self

    def solve(self) -> 'PotentialFlowProblem':
        """
        Call to solve the potential flow problems, storing results in self.results

        Returns
        -------
        PotentialFlowProblem
            object for which all problems defined are solved
        """
        assert self.rad_p is not None and self.diff_p is not None
        self.results = cpt.BEMSolver(green_function = gf, method='direct').solve_all(
            problems=self.rad_p + self.diff_p,
            n_jobs=self.n_jobs,
            progress_bar=True,
        )
        return self
    
    def to_df(self, column_map: dict, dof_map: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Convert results to a tuple of dataframes:
            1. Added mass
            2. Damping
            3. Real part of excitation forces
            4. Complex part of excitation forces

        Parameters
        ----------
        column_map : dict
            dict containing the mapping of column names
        dof_map : dict
            dict containing the order of degrees of freedom

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            Hydrodynamic coefficients as listed above
        """
        assert self.results != None
        # Results to dataset
        self.dataset = cpt.assemble_dataset(self.results)
        # Results to dataframe
        self.df = separate_complex_values(self.dataset).to_dataframe()
        return process(self.df, column_map=column_map, dof_map=dof_map)

    def save(self, A: str, B: str, F_real: str, F_complex: str, column_map: dict, dof_map: dict) -> 'PotentialFlowProblem':
        """
        Writing csv file to specified path

        Parameters
        ----------
        path : str
            path to where to write the solution

        Returns
        -------
        PotentialFlowProblem
            writing hydrodynamic solutions to .csv file
        """
        assert self.results != None
        assert all([i.endswith('.csv') for i in [A, B, F_real, F_complex]])
        # Added mass
        dA, dB, dF_r, dF_c = self.to_df(column_map, dof_map)
        dA.to_csv(A)
        # Damping
        dB.to_csv(B)
        # Froude-Krylov and excitation forces
        dF_r.to_csv(F_real) # Real part
        dF_c.to_csv(F_complex) # Complex part
        return self
    
    def setup_radiation_problem(self, omega: float, radiating_dof: str) -> cpt.RadiationProblem: # for dof in body.dofs = radiating...
        """
        The radiation coefficients allow us to obtain added mass and dampning

        Parameters
        ----------
        omega : float
            frequency for which to setup the radiation problem
        radiating_dof : str
            dof for which we want to solve the radiation problem

        Returns
        -------
        cpt.RadiationProblem
            instance of radiation problem based on omega, wave_direction and dof
        """
        return cpt.RadiationProblem(
            body=self.body,
            water_depth=self.water_depth,
            omega=omega,
            forward_speed=0, # ASSUMING ZERO SPEED CONDITIONS HERE
            rho=self.rho,
            g=self.g,
            radiating_dof=radiating_dof
        )
    
    def setup_diffraction_problem(self, omega: float, wave_direction: float) -> cpt.DiffractionProblem: # for dof in body.dofs = radiating...
        """
        The diffraction coefficients allow us to compute the wave loads on the ship

        Parameters
        ----------
        omega : float
            frequency of wave
        wave_direction : float
            direction of wave

        Returns
        -------
        cpt.DiffractionProblem
            frequency and direction dependent diffraction problem
        """
        return cpt.DiffractionProblem(
            body=self.body,
            water_depth=self.water_depth,
            omega=omega,
            forward_speed=0, # ASSUMING ZERO SPEED CONDITIONS HERE
            wave_direction=wave_direction,
            rho=self.rho,
            g=self.g
        )