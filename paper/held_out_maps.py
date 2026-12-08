"""Paper figure: DFT potential, predicted potential and error of one held-out wrinkle.

    python paper/held_out_maps.py data/pinn/<run> 10077 data/pinn/figures/held_out_maps      # -> .svg and .png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinn.plots import draw_map, map_grid, map_panels, panel_rows, plt  # noqa: E402
from pinn.training import load_run  # noqa: E402

run, wid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model, data, *_ = load_run(run)
rows, X, Z, extent, dots = map_grid(data, wid, 0.05)
plt.rcParams.update({"font.size": 9})
fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9))
for ax, image in zip(axes, panel_rows(map_panels(model, data, rows, X, Z)[0])):
    draw_map(fig, ax, image, extent, dots)
    ax.set_xlabel(r"$x$ (Å, from apex)")
axes[0].set_ylabel(r"$y$ (Å)")
fig.tight_layout()
Path(out).parent.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"wrote {out}.svg/.png")
