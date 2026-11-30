"""Number densities, macroscopic cross sections and mean free paths.

A :class:`Material` is defined by its density and by the number of atoms of
each nuclide in one "formula unit" (one molecule of H2O: 2 H1 and 1 O16).
Fractional counts are allowed, which is how enrichment is handled::

    >>> from reactorphys import Material
    >>> water = Material.from_formula(1.0, {"H1": 2, "O16": 1})
    >>> round(water.macro_xs("s"), 3)
    1.463
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Union

from .constants import AVOGADRO, BARN, THERMAL_SPEED_CM_S
from .data import Nuclide, get

NuclideLike = Union[str, Nuclide]

_REACTIONS = {"a": "sigma_a", "s": "sigma_s", "f": "sigma_f"}


def number_density(density: float, molar_mass: float) -> float:
    """Number of formula units per cm^3: N = rho * N_A / M.

    Parameters
    ----------
    density : float
        Mass density in g/cm^3.
    molar_mass : float
        Molar mass of the formula unit in g/mol.
    """
    if density <= 0 or molar_mass <= 0:
        raise ValueError("density and molar_mass must be positive")
    return density * AVOGADRO / molar_mass


def atom_to_mass_enrichment(atom_fraction: float, m235: float = 235.0439, m238: float = 238.0508) -> float:
    """Convert a U235 atom fraction into a mass (weight) fraction."""
    _check_fraction(atom_fraction)
    return atom_fraction * m235 / (atom_fraction * m235 + (1 - atom_fraction) * m238)


def mass_to_atom_enrichment(mass_fraction: float, m235: float = 235.0439, m238: float = 238.0508) -> float:
    """Convert a U235 mass (weight) fraction into an atom fraction."""
    _check_fraction(mass_fraction)
    return (mass_fraction / m235) / (mass_fraction / m235 + (1 - mass_fraction) / m238)


def _check_fraction(x: float) -> None:
    if not 0 <= x <= 1:
        raise ValueError(f"a fraction must be between 0 and 1, got {x}")


@dataclass
class Material:
    """Homogeneous material made of a set of nuclides.

    Use :meth:`from_formula` rather than the constructor.
    """

    density: float
    composition: dict[Nuclide, float] = field(default_factory=dict)

    @classmethod
    def from_formula(cls, density: float, formula: Mapping[NuclideLike, float]) -> "Material":
        """Build a material from its density (g/cm^3) and atoms per formula unit.

        Nuclides can be given by name (looked up in :data:`reactorphys.data.NUCLIDES`)
        or as :class:`~reactorphys.data.Nuclide` objects to use custom data.
        """
        composition = {}
        for nuc, count in formula.items():
            nuclide = get(nuc) if isinstance(nuc, str) else nuc
            if count < 0:
                raise ValueError(f"negative atom count for {nuclide.name}")
            composition[nuclide] = composition.get(nuclide, 0.0) + float(count)
        if not composition:
            raise ValueError("a material needs at least one nuclide")
        return cls(density=density, composition=composition)

    @classmethod
    def uo2(cls, enrichment: float, density: float = 10.6, by_mass: bool = False) -> "Material":
        """Uranium dioxide with a given U235 enrichment.

        ``enrichment`` is an atom fraction (e.g. 0.045), or a mass fraction if
        ``by_mass`` is True.
        """
        e = mass_to_atom_enrichment(enrichment) if by_mass else enrichment
        _check_fraction(e)
        return cls.from_formula(density, {"U235": e, "U238": 1 - e, "O16": 2})

    @property
    def molar_mass(self) -> float:
        """Molar mass of one formula unit (g/mol)."""
        return sum(n.mass * c for n, c in self.composition.items())

    @property
    def formula_density(self) -> float:
        """Formula units (molecules) per cm^3."""
        return number_density(self.density, self.molar_mass)

    def number_densities(self) -> dict[str, float]:
        """Atoms per cm^3 of each nuclide, keyed by nuclide name."""
        n = self.formula_density
        return {nuc.name: c * n for nuc, c in self.composition.items()}

    def macro_xs(self, reaction: str = "t") -> float:
        """Macroscopic cross section Sigma = sum_i N_i sigma_i (1/cm).

        ``reaction`` is ``"a"`` (absorption), ``"s"`` (scattering),
        ``"f"`` (fission) or ``"t"`` (total = absorption + scattering).
        """
        if reaction == "t":
            return self.macro_xs("a") + self.macro_xs("s")
        try:
            attr = _REACTIONS[reaction]
        except KeyError:
            raise ValueError("reaction must be one of 'a', 's', 'f', 't'") from None
        n = self.formula_density
        return sum(c * n * getattr(nuc, attr) * BARN for nuc, c in self.composition.items())

    def mean_free_path(self, reaction: str = "t") -> float:
        """Mean free path 1/Sigma (cm). Infinite if the cross section is zero."""
        sigma = self.macro_xs(reaction)
        return float("inf") if sigma == 0 else 1.0 / sigma

    def mean_travel_time(self, reaction: str = "t", speed: float = THERMAL_SPEED_CM_S) -> float:
        """Mean time (s) before the given reaction, for monokinetic neutrons."""
        return self.mean_free_path(reaction) / speed

    def summary(self) -> str:
        """Human-readable summary of densities, cross sections and mean free paths."""
        lines = [f"Material: density {self.density} g/cm3, M = {self.molar_mass:.3f} g/mol"]
        for name, n in self.number_densities().items():
            lines.append(f"  N({name}) = {n:.4e} /cm3")
        for r, label in [("a", "absorption"), ("s", "scattering"), ("f", "fission"), ("t", "total")]:
            sig = self.macro_xs(r)
            if sig:
                lines.append(f"  Sigma_{r} = {sig:.4e} /cm   ({label}, mean free path {1 / sig:.4g} cm)")
        return "\n".join(lines)
