"""reactorphys: a small, readable reactor physics toolkit for students.

Modules
-------
materials       number densities, macroscopic cross sections, mean free paths
multiplication  four-factor formula, leakage, reactivity
kinetics        point kinetics (one or six delayed groups)
moderation      slowing down: alpha, xi, number of collisions, moderating ratio
data            small table of thermal nuclear data
constants       physical constants and units
"""

from . import constants, data, kinetics, materials, moderation, multiplication
from .data import NUCLIDES, Nuclide
from .kinetics import PointKinetics
from .materials import Material

__all__ = [
    "Material",
    "Nuclide",
    "NUCLIDES",
    "PointKinetics",
    "constants",
    "data",
    "kinetics",
    "materials",
    "moderation",
    "multiplication",
]

__version__ = "0.1.0"
