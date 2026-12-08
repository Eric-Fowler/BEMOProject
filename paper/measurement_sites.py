"""Paper figure: where the three rows of Table 1 are measured, on one wrinkle.

    python paper/measurement_sites.py 10077 data/pinn/figures/measurement_sites      # -> .svg and .png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper.table1 import SPECS  # noqa: E402
from pinn.sheet import measured_steps, merge_close  # noqa: E402
from pinn.train_val_test_split import load_split  # noqa: E402

H, D_FAR = 3.0, 2.5                                            # A: half height of the steps; row 3 starts here
C1, C2, C3 = "#1C3B65", "#D88A35", "#087F8C"

wid, out = int(sys.argv[1]), sys.argv[2]
d = pd.concat(load_split(extra_labels=SPECS, only_recipe="diffuse"))
d = d[d.wrinkle == wid]
atoms, grid, lx = d[d.g == 1], d[d.g == 0], float(d.Lx.iloc[0])
near, far = grid[grid.d_atom < H + 2.5], grid[grid.d_atom >= D_FAR]
a = merge_close(atoms[["x", "z"]].to_numpy(np.float64), lx, 0.45)
i, inner, outer, *_ = measured_steps(a, lx, near[["x", "z"]].to_numpy(), near.pot.to_numpy(), H)
inner[:, 0] += lx * np.round((a[i, 0] - inner[:, 0]) / lx)      # undo the periodic wrap: draw each pair around its atom
outer[:, 0] += lx * np.round((a[i, 0] - outer[:, 0]) / lx)
z0 = atoms.z.max()

plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.scatter(far.x, far.z, s=0.6, c=C3, alpha=0.25, lw=0, rasterized=True)
ax.scatter(atoms.x, atoms.z, s=2.5, c="k", lw=0, zorder=3)
ax.plot([inner[:, 0], outer[:, 0]], [inner[:, 1], outer[:, 1]], color=C2, lw=0.6, alpha=0.8, zorder=2)
ax.scatter(*np.r_[inner, outer].T, s=3, c=C2, lw=0, zorder=4)
ax.plot([0, 0], [z0 - H, z0 + H], "o-", color=C1, lw=1.6, ms=4, mew=0, zorder=5)


def tag(number, xy, text_xy, colour):
    ax.annotate(number, xy, xytext=text_xy, ha="center", va="center", color="w", fontsize=8, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="circle,pad=0.2", fc=colour, ec="none"), arrowprops=dict(arrowstyle="-", color=colour, lw=0.8))


up = np.where(inner[:, 1:] > outer[:, 1:], inner, outer)        # the upper point of each pair
j = np.argmin(np.abs(a[i, 0] + 22) + 10 * (a[i, 1] > 10))       # a site on the flat part, left
tag("1", (0, z0 + H), (9, z0 + H + 4), C1)
tag("2", up[j], (a[i[j], 0], a[i[j], 1] + H + 9), C2)
tag("3", (18, 30), (18, 30), C3)
ax.set(xlim=(d.x.min() - 1, d.x.max() + 1), ylim=(d.z.min() - 1, d.z.max() + 1), aspect="equal",
       xlabel=r"$x$ (Å, from apex)", ylabel=r"$y$ (Å)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path(out).parent.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"wrote {out}.svg/.png: {len(i)} step sites, {len(far)} points beyond {D_FAR} A")
