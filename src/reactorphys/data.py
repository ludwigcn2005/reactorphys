"""Small library of thermal (2200 m/s) nuclear data used in teaching.

Values are typical textbook figures, rounded. They are meant for exercises and
orders of magnitude, not for design calculations: use evaluated libraries
(ENDF/B, JEFF) through a dedicated code such as OpenMC for that.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Nuclide:
    """Thermal microscopic data of one nuclide.

    Cross sections are in barns. ``sigma_a`` is the total absorption
    (fission + radiative capture).
    """

    name: str
    mass: float  # atomic mass (u, i.e. g/mol)
    sigma_a: float
    sigma_s: float
    sigma_f: float = 0.0
    nu: float = 0.0  # neutrons emitted per fission

    @property
    def sigma_c(self) -> float:
        """Radiative (sterile) capture cross section, sigma_a - sigma_f."""
        return self.sigma_a - self.sigma_f

    @property
    def eta(self) -> float:
        """Reproduction factor nu * sigma_f / sigma_a (0 for non-fissile nuclides)."""
        return self.nu * self.sigma_f / self.sigma_a if self.sigma_a else 0.0


NUCLIDES: dict[str, Nuclide] = {
    n.name: n
    for n in [
        Nuclide("H1", 1.00794, sigma_a=0.332, sigma_s=20.0),
        Nuclide("H2", 2.01410, sigma_a=0.00051, sigma_s=4.25),
        Nuclide("Be9", 9.01218, sigma_a=0.0076, sigma_s=6.34),
        Nuclide("C12", 12.0107, sigma_a=0.00337, sigma_s=4.94),
        Nuclide("O16", 15.9994, sigma_a=0.00019, sigma_s=3.76),
        Nuclide("B10", 10.0129, sigma_a=3840.0, sigma_s=2.2),
        Nuclide("U235", 235.0439, sigma_a=681.0, sigma_s=13.8, sigma_f=582.0, nu=2.43),
        Nuclide("U238", 238.0508, sigma_a=2.7, sigma_s=8.9),
        Nuclide("Pu239", 239.0522, sigma_a=1013.0, sigma_s=7.9, sigma_f=742.0, nu=2.88),
    ]
}
"""Default nuclide table, indexed by name (e.g. ``NUCLIDES["U235"]``)."""


def get(name: str) -> Nuclide:
    """Return a nuclide of the default table, with a helpful error message."""
    try:
        return NUCLIDES[name]
    except KeyError:
        known = ", ".join(sorted(NUCLIDES))
        raise KeyError(f"Unknown nuclide {name!r}. Known nuclides: {known}") from None
