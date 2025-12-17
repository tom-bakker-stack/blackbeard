import pandas as pd
import numpy as np
from functools import partial

def pivot(df: pd.DataFrame, col: str, re: bool, column_map: dict, dof_map: dict) -> pd.DataFrame:
    # Data in df should contain the same components as [3]
    return (
        df[df[column_map['complex']] == ('re' if re else 'im')] # Extraction of real and imag compoennt
        [[column_map['influenced_dof'], column_map['radiating_dof'], col]] # Extraction of relevant column
        .pivot(columns=column_map['influenced_dof'], index=column_map['radiating_dof'], values=col) # Creating pivot table for rectangular data
        # Ensuring the columns and rows are in the correct dof order
        .sort_index(key=lambda x: x.map(dof_map)).transpose()
        .sort_index(key=lambda x: x.map(dof_map)).transpose()
        .fillna(0)
    )

def extract_A(df: pd.DataFrame, column_map: dict, dof_map: dict) -> pd.DataFrame:
    # For added mass we do not consider directional term
    (_, df) = next(iter(df.groupby(column_map['wave_direction'])))
    assert df is not None
    # Extracting added mass matrix
    return df.groupby(column_map['omega'], group_keys=True).apply(
        lambda x: pivot(x, col=column_map['added_mass'], re=True, column_map=column_map, dof_map=dof_map)
    )

def extract_B(df: pd.DataFrame, column_map: dict, dof_map: dict) -> pd.DataFrame:
    # For damping we do not consider directional term
    (_, df) = next(iter(df.groupby(column_map['wave_direction'])))
    return df.groupby(column_map['omega'], group_keys=True).apply(
        lambda x: pivot(x, col=column_map['radiation_damping'], re=True, column_map=column_map, dof_map=dof_map)
    )

def extract_F(df: pd.DataFrame, column_map: dict, dof_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Removing the infinite frequencies from the force dataset, as these are spurious
    filtered_df = df[df[column_map['omega']] != np.inf]
    return (
        filtered_df.groupby([column_map['omega'], column_map['wave_direction']]).apply(
            lambda x: pivot(x, column_map['excitation_force'], True, column_map=column_map, dof_map=dof_map).mean(axis=0)
        ), filtered_df.groupby([column_map['omega'], column_map['wave_direction']]).apply(
            lambda x: pivot(x, column_map['excitation_force'], False, column_map=column_map, dof_map=dof_map).mean(axis=0)
        )
    )
    
def process(df: pd.DataFrame, column_map: dict, dof_map: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.reset_index().rename(columns=column_map)
    A = extract_A(df, column_map, dof_map)
    B = extract_B(df, column_map, dof_map)
    F_r, F_c = extract_F(df, column_map, dof_map)
    return A, B, F_r, F_c