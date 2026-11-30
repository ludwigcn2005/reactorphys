# reactorphys

[![tests](https://github.com/ludwigcn2005/reactorphys/actions/workflows/tests.yml/badge.svg)](https://github.com/ludwigcn2005/reactorphys/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small, readable **reactor physics toolkit** for students and teachers.

`reactorphys` covers the classic first-course calculations of neutronics: number densities and macroscopic cross sections, mean free paths, the four-factor formula, reactivity, point kinetics and moderation. Every function is short, documented and tested against hand-solved exercises, so the code can be read next to the course.

It sits between the pocket calculator and full transport codes such as [OpenMC](https://github.com/openmc-dev/openmc): use it to learn, check homework or build intuition, not to design reactors.

> 🇫🇷 Projet né de cours de physique des réacteurs en école d'ingénieurs. Les exemples reprennent des exercices classiques (sphère d'U235, cellule UO2/eau, saut prompt…).

## Install

```bash
pip install git+https://github.com/ludwigcn2005/reactorphys
```

Requires Python ≥ 3.10 and NumPy. For development:

```bash
git clone https://github.com/ludwigcn2005/reactorphys
cd reactorphys
python -m venv .venv
.venv/Scripts/activate        # Windows (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"
pytest
```

## Quick tour

### Cross sections and mean free paths

```python
from reactorphys import Material

fuel = Material.uo2(enrichment=0.045)          # UO2, 4.5 % U235 (atom fraction), 10.6 g/cm3
fuel.macro_xs("a")                             # 0.786 /cm  (absorption)
fuel.mean_free_path("a")                       # 1.27 cm

water = Material.from_formula(1.0, {"H1": 2, "O16": 1})
water.macro_xs("s") / water.macro_xs("a")      # ~66 scatterings per absorption
print(fuel.summary())                          # all densities and cross sections
```

Custom data are just `Nuclide` objects:

```python
from reactorphys import Material, Nuclide

h = Nuclide("H", 1.008, sigma_a=0.33, sigma_s=20.0)
o = Nuclide("O", 16.0, sigma_a=2.7e-4, sigma_s=3.8)
Material.from_formula(1.0, {h: 2, o: 1}).mean_free_path("t")   # 0.67 cm
```

### Four-factor formula and reactivity

```python
from reactorphys import multiplication as m

eta = m.eta(nu=2.43, sigma_f=585, sigma_a=585 + 98)    # 2.08
k_inf = m.k_infinity(eps=1, p=1, f=1, eta=eta)          # pure U235 sphere
m.non_leakage_probability(k_eff=1.15374, k_inf=k_inf)  # 0.554

m.to_pcm(m.reactivity(0.995))                           # -502.5 pcm
m.state(0.001, beta=0.0065)                             # 'delayed supercritical'
```

### Point kinetics (1 or 6 delayed groups)

```python
import numpy as np
from reactorphys import PointKinetics
from reactorphys.kinetics import prompt_jump

pk = PointKinetics.one_group(beta=0.0065, decay=0.08, generation_time=1e-5)
prompt_jump(0.001, 0.0065)                    # 1.18
pk.period(0.001)                              # 68.8 s
pk.step_response(0.001, [30.0], n0=10, t0=10) # [15.8]  (exact, includes the prompt jump)

six = PointKinetics.u235_six_groups()         # Keepin data for U235
six.period(-10)                               # about -80 s: the slowest precursor limits a scram
times = np.linspace(0, 20, 201)
six.simulate(times, rho=lambda t: 0.001 * (t > 5))   # any rho(t): +100 pcm at t = 5 s
```

The constant-reactivity solution uses the eigenvalues of the kinetics matrix, which are exactly the roots of the inhour equation (`pk.roots(rho)`).

### Moderation

```python
from reactorphys import moderation as mod

mod.xi(12)                                    # 0.158 (graphite)
mod.collisions_to_slow_down(2e6, 0.025, A=1)  # 18 collisions in hydrogen
```

See [`examples/`](examples) for complete scripts.

## What is inside

| Module | Content |
|---|---|
| `materials` | `Material` (number densities, Σ, mean free paths, travel times), enrichment conversions |
| `multiplication` | η, f, k∞, k_eff, non-leakage, reactivity in pcm and dollars, reactor state |
| `kinetics` | `PointKinetics` (any number of groups, inhour roots, period, exact step response, ρ(t) simulation), one-group formulas |
| `moderation` | α, ξ, mixtures, number of collisions, moderating power and ratio |
| `data` | small table of thermal (2200 m/s) data: H1, H2, Be9, C12, O16, B10, U235, U238, Pu239 |

## Limits

- One energy group (thermal) for cross sections: fast-spectrum systems are only approximated.
- Data are rounded textbook values, not evaluated libraries.
- Point kinetics ignores spatial effects and feedbacks (temperature, xenon).

## Roadmap

- [ ] Diffusion: diffusion length, buckling of simple geometries, critical size
- [ ] Six-factor formula with fast/thermal leakage
- [ ] Temperature feedback in point kinetics
- [ ] Radioactive decay and Bateman chains (Xe-135, Pu-239 build-up)
- [ ] Jupyter notebooks of solved exercises
- [ ] Publication on PyPI

Contributions, issues and exercise ideas are welcome.

## License

[MIT](LICENSE)
