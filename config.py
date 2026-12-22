from __future__ import annotations

import os
from dataclasses import dataclass

from ruamel.yaml import YAML


@dataclass(frozen=True)
class Config:
    """Lightweight, read-only view over the parsed ``config.yml``.

    Parameters
    ----------
    raw : dict
        The nested dictionary produced by parsing the YAML file.

    Notes
    -----
    Access is deliberately dictionary-based (``config['hydrogen']['out']``) to
    stay close to the YAML structure. Helper methods are provided only for the
    common path-building operations that were previously duplicated across
    modules.
    """

    raw: dict

    @classmethod
    def load(cls, path: str = "config.yml") -> "Config":
        """Load and parse a configuration file from disk.

        Parameters
        ----------
        path : str, optional
            Path to the YAML configuration file, by default ``"config.yml"``.

        Returns
        -------
        Config
            The parsed configuration.
        """
        with open(path) as f:
            return cls(YAML().load(f))

    def __getitem__(self, key: str):
        return self.raw[key]

    def hydro_path(self, file: str) -> str:
        """Build a path to a hydro-coefficient file inside the output folder.

        Parameters
        ----------
        file : str
            File name relative to ``resources/<hydrogen.out>/``.

        Returns
        -------
        str
            The full path ``<resources>/<hydrogen.out>/<file>``.
        """
        folder = os.path.join(self.raw["resources"], self.raw["hydrogen"]["out"])
        # The output folder is git-ignored, so a fresh clone does not have it yet
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, file)

    def resource_path(self, file: str) -> str:
        """Build a path to a file inside the top-level ``resources`` folder.

        Parameters
        ----------
        file : str
            File name relative to ``resources/``.

        Returns
        -------
        str
            The full path ``<resources>/<file>``.
        """
        return os.path.join(self.raw["resources"], file)
