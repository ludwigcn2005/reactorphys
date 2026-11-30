"""Reactivity step in a critical reactor: one delayed group vs six groups.

Run with:  python examples/point_kinetics.py
Install matplotlib (pip install "reactorphys[plot]") to see the curves.
"""

import numpy as np

from reactorphys import PointKinetics
from reactorphys.kinetics import prompt_jump

rho = 0.001  # +100 pcm
t = np.linspace(0, 60, 601)

one = PointKinetics.one_group(beta=0.0065, decay=0.08, generation_time=1e-5)
six = PointKinetics.u235_six_groups(generation_time=1e-5)

print(f"Reactivity step: {rho * 1e5:.0f} pcm (beta = {one.beta_total * 1e5:.0f} pcm)")
print(f"Prompt jump n+/n0 : {prompt_jump(rho, one.beta_total):.3f}")
for name, model in (("1 group ", one), ("6 groups", six)):
    n = model.step_response(rho, t)
    print(f"{name}: period = {model.period(rho):6.1f} s, n(60 s)/n0 = {n[-1]:.2f}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed: skipping the plot")
else:
    plt.plot(t, one.step_response(rho, t), label="1 delayed group")
    plt.plot(t, six.step_response(rho, t), label="6 delayed groups (U235)")
    plt.xlabel("time (s)")
    plt.ylabel("n(t) / n0")
    plt.title("Response to a +100 pcm reactivity step")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
