"""Figures of a run: truth / prediction / error maps, the same along the unrolled sheet, the learned charges, error bars.

    python -m pinn.plots data/pinn/<run>      # redraw the per-wrinkle figures of a finished run
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from pinn.sheet import sheet_curve
from pinn.train_val_test_split import BUNDLE, RECIPES, wrinkle_sources
from pinn.training import ROOT, held_out_points, load_run, model_at

EPS0 = 0.0055263494          # e / (V A)
FINE_CACHE = ROOT / "data" / "pinn" / "fine_truth"
MAP_COLS = [("pot", r"$\phi$ (V)"), ("Ex", r"$E_x$ (V/Å)"), ("Ey", r"$E_y$ (V/Å)")]
TRUTH, PRED, ERROR, GREY = "#3d3d3a", "#2a78d6", "#d6612a", "#a8a7a0"


def save_fig(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(Path(out) / f"{name}.{ext}", dpi=120)
    plt.close(fig)


def fine_truth(wid, spacing=0.1):
    """The DFT potential and field of wrinkle `wid` on a `spacing` A grid ({x, z, pot, Ex, Ey}), or None when its
    fields3d.npz is not on this machine. The training table's 0.3 A rows are too coarse to interpolate near the atoms.
    Cached in FINE_CACHE."""
    import glob
    recipe = RECIPES[wid // 10000]
    name = {c["wrinkle"]: c["name"] for c in json.loads((Path(BUNDLE) / "pinn" / "pinn_dataset.json").read_text())["cells"]}.get(wid % 10000)
    if name is None:
        return None
    f = FINE_CACHE / f"{recipe}_{name}_{spacing:g}.npz"
    if f.exists():
        return dict(np.load(f))
    if recipe == "dzp":
        dirs = [Path(q).parent for q in glob.glob(str(ROOT / "data" / "dft" / "**" / name / "fields3d.npz"), recursive=True)
                if "diffuse" not in q and "pw" not in q]
    else:
        dirs = [ROOT / c["label_dir"] for t in sorted(glob.glob(str(ROOT / "data" / "pinn" / "fidelity" / f"*{recipe}*.json")))
                for c in json.loads(Path(t).read_text())["cells"] if c["name"] == name]
        dirs = [d for d in dict.fromkeys(dirs) if (d / "fields3d.npz").exists()]
    if len(dirs) != 1:
        return None
    from dataset.export_pinn import export_cell
    df, _ = export_cell(dirs[0], wid, spacing, zpad=6.0, r_min=2.5, min_d_atom=0.7)
    m = df["g"] == 0
    out = {k: np.asarray(df[k][m], np.float32) for k in ("x", "z", "pot", "Ex", "Ey")}
    FINE_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def map_panels(model, data, rows, X, Z, rho=False):
    """[(key, label, truth, prediction, error, lo, hi, e)] of pot, Ex, Ey at points (X, Z) (A) of one held-out wrinkle
    (rows: its row mask); lo..hi and -e..e are colour ranges. The truth is interpolated linearly between DFT grid points.
    Errors are NaN where there are no labels: within 0.7 A of an atom, and across those holes.
    rho: also the charge density eps0 div E (X, Z must be a regular grid)."""
    x, z, w, g, grid, true = held_out_points(data)
    pred = model_at(model, data, rows, X, Z)
    P, atoms, label = np.c_[X.ravel(), Z.ravel()], rows & (g > 0.5), rows & grid
    wid = int(w[rows][0])
    src = {"x": x[label].numpy(), "z": z[label].numpy(), **{k: v[label].numpy() for k, v in true.items()}}
    fine = fine_truth(wid)
    if fine is not None:                                        # use it only if it agrees with the held-out rows
        d, i = cKDTree(np.c_[fine["x"], fine["z"]]).query(np.c_[src["x"], src["z"]])
        if d.max() < 1e-3 and np.abs(fine["pot"][i] - src["pot"]).max() < 1e-3:
            src = fine
        else:
            print(f"map_panels: wrinkle {wid}: the 0.1 A fields do not match the table; using the table", flush=True)
    else:
        print(f"map_panels: wrinkle {wid}: no 0.1 A fields here; using the 0.3 A table", flush=True)
    pts = np.c_[src["x"], src["z"]]
    tree = cKDTree(pts)
    gap = 0.75 * float(np.median(tree.query(pts, k=2)[0][:, 1]))
    hole = ((cKDTree(np.c_[x[atoms], z[atoms]]).query(P)[0] < 0.7) | (tree.query(P)[0] > gap)).reshape(X.shape)
    out = []

    def add(key, name, truth, p, lo, hi):
        err = np.where(hole, np.nan, p - truth)
        out.append((key, name, truth, p, err, lo, hi, max(float(np.nanpercentile(np.abs(err), 99)), 1e-9)))

    for k, name in MAP_COLS:
        truth = griddata(pts, src[k], (X, Z), method="linear")
        truth = np.where(np.isfinite(truth), truth, griddata(pts, src[k], (X, Z), method="nearest"))
        t = true[k][label]
        hi = torch.quantile(t if k == "pot" else t.abs(), 0.99).item()
        add(k, name, truth, pred[k], torch.quantile(t, 0.01).item() if k == "pot" else -hi, hi)
    if rho:
        hx, hz = float(X[0, 1] - X[0, 0]), float(Z[1, 0] - Z[0, 0])
        div = lambda i: EPS0 * (np.gradient(out[1][i], hx, axis=1) + np.gradient(out[2][i], hz, axis=0))  # noqa: E731
        t, p = (np.where(hole, np.nan, div(i)) for i in (2, 3))
        hi = float(np.nanpercentile(np.abs(t), 99))
        add("rho", r"$\rho = \varepsilon_0 \nabla\cdot E$ (e/Å$^3$)", t, p, -hi, hi)
    return out


def map_cmap(name="jet"):
    cm = matplotlib.colormaps[name].copy()
    cm.set_bad("#d9d9d6")                       # no labels: light grey
    return cm


def panel_rows(panel):
    """The three images of one map_panels entry: (image, title, vmin, vmax), blank where there are no labels."""
    _, label, truth, pred, err, lo, hi, e = panel
    blank = lambda img: np.where(np.isnan(err), np.nan, img)  # noqa: E731
    return ((blank(truth), f"truth: {label}", lo, hi), (blank(pred), f"predicted: {label}", lo, hi),
            (err, f"error (pred. $-$ truth): {label}", -e, e))


def draw_map(fig, ax, image, extent, dots, aspect="equal"):
    img, title, vmin, vmax = image
    im = ax.imshow(img, origin="lower", extent=extent, cmap=map_cmap(), vmin=vmin, vmax=vmax, aspect=aspect)
    ax.scatter(*dots, s=0.3, c="k", linewidths=0, rasterized=True)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)


def map_grid(data, wid, spacing):
    """(row mask, X, Z, imshow extent, atom (x, z)) of a regular grid over held-out wrinkle `wid`."""
    x, z, w, g, _, _ = held_out_points(data)
    rows = w == wid
    if not rows.any():
        raise ValueError(f"wrinkle {wid} is not held out in this run")
    xs, zs = (np.arange(v[rows].min().item(), v[rows].max().item() + spacing, spacing) for v in (x, z))
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    h, at = spacing / 2, rows & (g > 0.5)
    return rows, X, Z, (xs[0] - h, xs[-1] + h, zs[0] - h, zs[-1] + h), (x[at].numpy(), z[at].numpy())


def example_wrinkles(data):
    """[(wrinkle id, label)]: the lowest held-out id of each data source."""
    s, first = wrinkle_sources(), {}
    for i in sorted(data.te["w"].unique().tolist()):
        first.setdefault(s.source[i % 10000], i)
    return [(i, f"held-out wrinkle {i}: {s.label[i % 10000]}") for i in sorted(first.values())]


def plot_wrinkles(model, data, out, title="BEMO"):
    for wid, label in example_wrinkles(data):
        plot_maps(model, data, out, title, wid, label)
        plot_unrolled(model, data, out, title, wid, label)
        plot_charges(model, data, out, title, wid, label)


def plot_maps(model, data, out, title, wid, wlabel, spacing=0.05):
    """Truth, prediction and error of pot, Ex, Ey and rho over the wrinkle's cell -> maps_w<wrinkle>"""
    rows, X, Z, extent, dots = map_grid(data, wid, spacing)
    panels = map_panels(model, data, rows, X, Z, rho=True)
    fig, axes = plt.subplots(3, len(panels), figsize=(4.5 * len(panels), 10.5), sharex=True, sharey=True)
    for c, panel in enumerate(panels):
        for ax, image in zip(axes[:, c], panel_rows(panel)):
            draw_map(fig, ax, image, extent, dots)
        axes[2, c].set_xlabel(r"$x$ (Å, from apex)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y$ (Å)")
    fig.suptitle(f"{title}: {wlabel}")
    fig.tight_layout()
    save_fig(fig, out, f"maps_w{wid}")


def sheet_frame(ax_, az, lx, n_modes=16, n=4000):
    """The sheet as a smooth periodic curve through the atoms (Fourier fit): arc length (A), n points and unit normals
    (pointing up on the flat part)."""
    from wrinkle_detection import shape_features as sf
    f = sf.features(np.c_[ax_, np.zeros_like(ax_), az], [lx, 0.0, 0.0], n_modes)
    c = sf.reconstruct(f, lx, n=n, n_modes=n_modes)
    tang = np.gradient(np.vstack([c[-1:] - [lx, 0], c, c[:1] + [lx, 0]]), axis=0)[1:-1]
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return s, c, np.c_[-tang[:, 1], tang[:, 0]]


def plot_unrolled(model, data, out, title, wid, wlabel, h_max=6.0, dt=0.05, dh=0.05):
    """plot_maps in the sheet's own coordinates (t: arc length along the sheet, h: distance from it along the normal), and
    the potential step across the sheet along t -> unrolled_w<wrinkle>"""
    x, z, w, g, _, _ = held_out_points(data)
    rows = w == wid
    at = rows & (g > 0.5)
    ax_, az_, lx = x[at].numpy(), z[at].numpy(), float(data.raw_te["Lx"][rows][0])
    s, c, nrm = sheet_frame(ax_, az_, lx)
    ts, hs = np.arange(0, s[-1], dt), np.arange(-h_max, h_max + dh / 2, dh)
    H, T = np.meshgrid(hs, ts, indexing="ij")
    X, Z = (np.interp(T, s, c[:, j]) + H * np.interp(T, s, nrm[:, j]) for j in (0, 1))
    k = np.argmin(np.hypot(ax_[:, None] - c[None, :, 0], az_[:, None] - c[None, :, 1]), axis=1)
    dots = (s[k], (ax_ - c[k, 0]) * nrm[k, 0] + (az_ - c[k, 1]) * nrm[k, 1])
    extent = (ts[0] - dt / 2, ts[-1] + dt / 2, hs[0] - dh / 2, hs[-1] + dh / 2)
    panels = map_panels(model, data, rows, X, Z)
    fig, axes = plt.subplots(3 * len(panels) + 1, 1, figsize=(16, 5.5 * len(panels) + 2.5), sharex=True)
    for ax, image in zip(axes, (im for p in panels for im in panel_rows(p))):
        draw_map(fig, ax, image, extent, dots, "auto")
        ax.set_ylabel(r"$h$ (Å)")
    # The step phi(t, -h) - phi(t, +h) at h = 3 A. Inside a collapsed loop the other wall is closer than that: there h
    # is half the gap, the first maximum of the distance to the nearest atom. Blank where that is under h_min.
    h0, h_min = 3.0, 1.0
    tree = cKDTree(np.c_[np.r_[ax_, ax_ - lx, ax_ + lx], np.r_[az_, az_, az_]])
    dist = tree.query(np.c_[X.ravel(), Z.ravel()])[0].reshape(X.shape)
    i0, k0 = int(np.argmin(np.abs(hs))), int(round(h0 / dh))
    k_eff = np.full(len(ts), k0)
    for side in (1, -1):
        d = dist[i0 + side * np.arange(k0 + 1)]
        falls = (np.arange(k0 + 1)[:-1, None] * dh >= h_min) & (d[1:] < d[:-1] - 1e-3)
        k_eff = np.minimum(k_eff, np.where(falls.any(0), falls.argmax(0), k0))
    tt, touch = np.arange(len(ts)), k_eff * dh < h_min
    true, pred = (np.where(touch, np.nan, 1000 * (v[i0 - k_eff, tt] - v[i0 + k_eff, tt])) for v in panels[0][2:4])
    ax = axes[-1]
    ax.fill_between(ts, 0, 1, where=(k_eff < k0) & ~touch, transform=ax.get_xaxis_transform(), color="#ececea", lw=0,
                    label=f"$h$ < {h0:g} Å: half the gap to the next wall")
    ax.fill_between(ts, 0, 1, where=touch, transform=ax.get_xaxis_transform(), color="#d9d9d6", lw=0,
                    label=f"walls closer than {2 * h_min:g} Å")
    fig.colorbar(matplotlib.cm.ScalarMappable(), ax=ax, shrink=0.8, pad=0.01).ax.set_visible(False)    # same width as the maps
    ax.plot(ts, true, color=TRUTH, lw=1.4, label="truth")
    ax.plot(ts, pred, color=PRED, lw=1.4, label="predicted")
    ax.plot(ts, pred - true, color=ERROR, lw=1.0, ls="--", label="error (pred. $-$ truth)")
    ax.axhline(0, color=GREY, lw=0.6)
    t_apex = s[int(np.argmax(c[:, 1]))]
    ax.axvline(t_apex, color=GREY, ls=":", lw=0.8)
    ax.text(t_apex, ax.get_ylim()[1], " apex", va="top", fontsize=9, color=TRUTH)
    ax.set(xlabel=r"$t$ (Å, arc length along the sheet)", ylabel=r"$\phi(t,-h)-\phi(t,+h)$ (mV)",
           title=rf"potential step across the sheet at $h = \pm{h0:g}$ Å; right axis: $\varepsilon_0 \times$ step = dipole per area")
    ax.secondary_yaxis("right", functions=(lambda v: v * 1e-3 * EPS0, lambda p: p / EPS0 * 1e3)).set_ylabel("e/Å")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top"]].set_visible(False)
    fig.suptitle(f"{title}: {wlabel}, unrolled along the sheet")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save_fig(fig, out, f"unrolled_w{wid}")


def sheet_charges(model, data, slot):
    """Along the ordered sheet of wrinkle `slot`: points (A), arc length (A), charge per area (e/A^2), dipole per area along
    the normal (e/A), normals. G ~ -2 ln r near an atom, so a model charge q is the line charge 4 pi eps0 phi_std q."""
    L, unit = data.L.item(), 4 * np.pi * EPS0 * data.phi_std.item()
    with torch.no_grad():
        q, p = (t[slot].cpu().numpy() for t in model.atom_terms())
    m = model.mask0[slot].cpu().numpy() > 0
    a = model.atoms0[slot].cpu().numpy()[m] * L + np.array([data.x_mean.item(), data.y_mean.item()])
    lx = data.lx[slot].item() * L
    c, ds, _, n = sheet_curve(a.astype(np.float64), lx)
    dx = c[:, None, 0] - a[None, :, 0]; dx -= lx * np.round(dx / lx)
    i = np.hypot(dx, c[:, None, 1] - a[None, :, 1]).argmin(1)              # curve point -> atom
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    return c, s, unit * q[m][i] / ds, unit * L * (p[m][i] * n).sum(1) / ds, n


def plot_charges(model, data, out, title, wid, wlabel):
    """The learned charge and dipole of the sheet -> charges_w<wrinkle>"""
    c, s, sigma, tau, n = sheet_charges(model, data, data.slot[wid])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.5), gridspec_kw=dict(height_ratios=[1.3, 1]))
    vm = np.abs(sigma).max()
    ax.plot(c[:, 0], c[:, 1], "-", color=GREY, lw=0.8, zorder=2)
    sc = ax.scatter(c[:, 0], c[:, 1], c=sigma, cmap="RdBu_r", vmin=-vm, vmax=vm, s=22, zorder=3)
    ax.quiver(c[:, 0], c[:, 1], *(tau[:, None] * n).T, angles="xy", scale_units="xy", scale=np.abs(tau).max() / 3.0,
              color=TRUTH, width=0.0025, zorder=4)                          # longest arrow: 3 A
    ax.set(xlabel=r"$x$ (Å)", ylabel=r"$y$ (Å)", aspect="equal")
    ax.set_title(f"{wlabel}\ncolour: charge per area $\\sigma$; arrows: dipole per area $\\tau$ along the normal "
                 f"(longest {np.abs(tau).max():.3g} e/Å)", fontsize=10)
    fig.colorbar(sc, ax=ax, label=r"$\sigma$ (e/Å$^2$)", shrink=0.8)
    bx2 = bx.twinx()
    lines = bx.plot(s, sigma, color=PRED, lw=1.4, label=r"$\sigma$ (e/Å$^2$)") + bx2.plot(s, tau, color=ERROR, lw=1.4, label=r"$\tau$ (e/Å)")
    bx.axhline(0, color=GREY, lw=0.6)
    bx.axvline(s[np.argmax(c[:, 1])], color=GREY, ls="--", lw=0.8)          # the apex
    bx.set(xlabel="arc length along the sheet (Å; dashed: apex)", ylabel=r"$\sigma$ (e/Å$^2$)")
    bx2.set_ylabel(r"$\tau$ (e/Å)")
    bx.legend(handles=lines, frameon=False, loc="upper left")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{title}: learned sheet charge", fontsize=11)
    fig.tight_layout()
    save_fig(fig, out, f"charges_w{wid}")


def plot_scatter(panels, out, title, n=20_000):
    """Predicted against true values on a random sample of the held-out points -> held_out"""
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8))
    for ax, (t, p, name) in zip(axes, panels):
        i = torch.randperm(len(t), generator=torch.Generator().manual_seed(0))[:n]
        ax.scatter(t[i], p[i], s=4, rasterized=True)
        ax.axline((0, 0), slope=1, color="k", ls="--")
        ax.set(xlabel=f"true {name}", ylabel=f"predicted {name}")
    fig.suptitle(f"{title} (held-out)")
    fig.tight_layout()
    save_fig(fig, out, "held_out")


def plot_history(hist, out):
    """-> history"""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(hist["phi"], alpha=0.8, label="train")
    ax.semilogy(hist["test_step"], hist["test_phi"], "o-", label="held-out")
    ax.set(xlabel="step", ylabel=r"$\phi$ loss (normalised)", title="near-field training")
    ax.legend()
    save_fig(fig, out, "history")


def plot_metrics(res, out, title):
    """Errors by distance from the atoms (against each band's own spread) and by held-out wrinkle -> metrics"""
    model_c, base_c, ink = PRED, GREY, TRUTH
    bands = res.get("by_d_atom", {})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    if bands:
        names = [rf"{k.split('-')[0]}–{k.split('-')[1].replace('inf', '∞')} Å" for k in bands]
        i = np.arange(len(bands))
        ax = axes[0]
        ax.bar(i - 0.2, [v["phi_rmse_V"] for v in bands.values()], 0.38, color=model_c, label="model")
        ax.bar(i + 0.2, [v["phi_rmse_V_constant"] for v in bands.values()], 0.38, color=base_c, label="band mean (constant)")
        ax.set(yscale="log", xticks=i, xticklabels=names, xlabel=r"distance to nearest atom $d_\mathrm{atom}$",
               ylabel=r"held-out $\phi$ RMSE (V)", title=r"$\phi$ error by distance from the atoms")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.legend(frameon=False)
        ax = axes[1]
        ax.bar(i, [v["field_rel_err"] for v in bands.values()], 0.5, color=model_c)
        ax.axhline(1.0, color=ink, ls="--", lw=1)
        ax.text(-0.45, 1.0, "predicting $E = 0$", va="bottom", ha="left", color=ink, fontsize=9)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        for k, v in enumerate(bands.values()):
            ax.text(k, v["field_rel_err"], f"{v['field_rel_err']:.2f}", ha="center", va="bottom", color=ink, fontsize=9)
        ax.set(xticks=i, xticklabels=names, xlabel=r"distance to nearest atom $d_\mathrm{atom}$",
               ylabel=r"held-out $|E - \hat E| / |E|$", title="field error by distance from the atoms")
    pw = np.sort(np.array(list(res["field_rel_err_per_wrinkle"].values())))
    ax = axes[2]
    ax.plot(np.arange(1, len(pw) + 1), pw, "o", ms=5, color=model_c)
    ax.axhline(res["field_rel_err"], color=ink, ls="--", lw=1)
    ax.text(1, res["field_rel_err"], f"all rows {res['field_rel_err']:.3f}", color=ink, fontsize=9, va="bottom")
    ax.set(xlabel="held-out wrinkle (sorted by error)", ylabel=r"$|E - \hat E| / |E|$ of the wrinkle",
           title="field error of each held-out wrinkle")
    fig.text(0.5, 0.005, rf"all held-out grid rows: $\phi$ RMSE {res['phi_rmse_V']:.3f} V (constant {res['phi_rmse_V_constant']:.3f} V), "
             rf"field relative error {res['field_rel_err']:.3f}", ha="center", color=ink, fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{title} (held-out)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_fig(fig, out, "metrics")


if __name__ == "__main__":
    plot_wrinkles(*load_run(sys.argv[1])[:2], sys.argv[1])
