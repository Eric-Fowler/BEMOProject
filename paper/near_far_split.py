"""Paper figure: the predicted potential of one held-out wrinkle split into far field + near field.

    python paper/near_far_split.py data/pinn/<run> 10077 data/pinn/figures/near_far_split      # -> .svg and .png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinn.plots import map_cmap, map_grid, map_panels, plt  # noqa: E402
from pinn.training import load_run, model_at  # noqa: E402

run, wid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model, data, *_ = load_run(run)
rows, X, Z, ext, dots = map_grid(data, wid, 0.1)
_, label, truth, total, err, lo, hi, e = map_panels(model, data, rows, X, Z)[0]
r_c = model.r_c
model.r_c = r_c * 1e-6                      # window shut: only the far field (+ phi0) is left
far = model_at(model, data, rows, X, Z)["pot"]
model.r_c = r_c
near = total - far
hole = np.isnan(err)                        # no labels (within 0.7 A of an atom): blank, as in the other map figures
inside = np.abs(near) > 1e-7                # where the window is open (d < r_c)

# phi RMSE vs the DFT truth, beyond and inside the window (label points only)
rm = lambda a, m: float(np.sqrt(np.nanmean(np.square(a[m]))))  # noqa: E731
ok = ~hole
m = float(np.nanpercentile(np.abs(near[ok & inside]), 99))     # shared top of the near and predicted colour scales
print(f"wrinkle {wid}: phi RMSE beyond r_c  far only {1e3 * rm(far - truth, ok & ~inside):.1f} mV, "
      f"full {1e3 * rm(total - truth, ok & ~inside):.1f} mV | inside r_c  far only {1e3 * rm(far - truth, ok & inside):.0f} mV, "
      f"full {1e3 * rm(total - truth, ok & inside):.0f} mV")

plt.rcParams.update({"font.size": 16})
jet = map_cmap()
flo, fhi = (1e3 * float(np.nanpercentile(far[ok & ~inside], q)) for q in (1, 99))   # far field on its own (mV) scale
panels = ((1e3 * far, r"$\hat\phi_\mathrm{far}$ (mV)", flo, fhi),
          (near, r"$\hat\phi_\mathrm{near}$ (V)", 0.0, m),
          (total, r"$\hat\phi_\mathrm{pred}$ (V)", 0.0, m))
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw=dict(wspace=0.75))
for ax, (img, title, vmin, vmax) in zip(axes, panels):
    im = ax.imshow(np.where(hole, np.nan, img), origin="lower", extent=ext, cmap=jet, vmin=vmin, vmax=vmax, aspect="equal")
    ax.scatter(*dots, s=0.6, c="k", linewidths=0, rasterized=True)
    ax.contour(X, Z, inside.astype(float), levels=[0.5], colors="k", linewidths=0.7, linestyles="--")
    ax.set_title(title, fontsize=16)
    ax.set_xlabel(r"$x$ (Å)")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
axes[0].set_ylabel(r"$y$ (Å)")
fig.canvas.draw()
for i, sym in ((0, "+"), (1, "=")):        # read the row as an equation
    x0 = axes[i].get_position().x1 + 0.055; x1 = axes[i + 1].get_position().x0
    fig.text((x0 + x1) / 2, 0.5, sym, fontsize=30, ha="center", va="center")
Path(out).parent.mkdir(parents=True, exist_ok=True)
for ext_ in ("svg", "png"):
    fig.savefig(f"{out}.{ext_}", dpi=300, bbox_inches="tight")
print(f"wrote {out}")
