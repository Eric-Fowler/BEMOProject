#!/usr/bin/env python3
"""Train BEMO (pinn/model.py) on the DFT table and score it on the held-out wrinkles. The defaults are the paper's settings.

    python run_pipeline/run.py train --config run_pipeline/configs/train_paper.toml --out data/pinn/<name> -- --cv-fold 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinn.far_field import fit_far_field  # noqa: E402
from pinn.geometry3d import projected_atoms  # noqa: E402
from pinn.model import BEMO, field  # noqa: E402
from pinn.sheet import merge_close  # noqa: E402
from pinn.train_val_test_split import load_split  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BANDS = ((0.0, 1.0), (1.0, 2.5), (2.5, float("inf")))   # distance to the nearest atom (A) for the held-out metrics
CHUNK = 50_000                                          # points per evaluation chunk
ALPHA = ["height", "width", "area"]
MERGE_A = 0.45       # atom points closer than this become one: the atoms of a column along y, split by thermal motion
EDGE_A = 10.0        # periodic images of the atoms are kept this far beyond the cell


class Data:
    """Normalised tensors of the training (tr) and held-out (te) tables, and every wrinkle's atoms.
    x and y (the simulation's z) share one length scale L; constants come from the training grid rows. Atom rows
    (grid = 0) carry no potential label. raw_te: held-out labels in physical units, on the CPU."""

    def __init__(self, train, test, device=DEVICE):
        self.device = device
        col = lambda df, c: torch.tensor(df[c].to_numpy(), dtype=torch.float32).reshape(len(df), -1)  # noqa: E731
        grid, a = train[train.grid == 1], col(train, ALPHA)
        x, y, phi = col(grid, "x"), col(grid, "z"), col(grid, "pot")
        self.x_mean, self.y_mean, self.L = x.mean(), y.mean(), torch.maximum(x.std(), y.std())
        self.phi_mean, self.phi_std = phi.mean(), phi.std()
        self.alpha_mean, self.alpha_std = a.mean(0), a.std(0)
        self._atoms([train, test])
        self.tr, self.te = self._tensors(train, col), self._tensors(test, col)
        self.raw_te = {c: col(test, c) for c in ("Ex", "Ey", "pot", "d_atom", "Lx")}

    def _tensors(self, df, col):
        alpha = (col(df, ALPHA) - self.alpha_mean) / self.alpha_std
        d = dict(x=(col(df, "x") - self.x_mean) / self.L, y=(col(df, "z") - self.y_mean) / self.L,
                 a=torch.cat([alpha, col(df.assign(slot=df.wrinkle.map(self.slot)), "slot")], 1),
                 phi=(col(df, "pot") - self.phi_mean) / self.phi_std, g=col(df, "g"), grid=col(df, "grid"),
                 d_atom=col(df, "d_atom"), w=torch.tensor(df["wrinkle"].to_numpy().astype(np.int64)).reshape(-1, 1))
        return {k: v.to(self.device) for k, v in d.items()}

    def _atoms(self, tables):
        """Padded arrays, one row per wrinkle (slot: {wrinkle id: row}):
          atoms0, mask0      merged atom points; padding repeats the first atom with mask 0
          atoms              the same with periodic images; padding far away
          atoms3, y3, logn3  every 3D atom: its (x, z) with images, its y, and log(1 / Ly) relative to the mean
          lx, ly3            the cell's periods"""
        base, per, p3s, lxs, lys = [], [], [], [], []
        self.slot = {}
        for df in tables:
            for w, s in df.groupby("wrinkle"):
                points, lx = s.loc[s.g == 1, ["x", "z"]].to_numpy(), float(s.Lx.iloc[0])
                a = merge_close(points, lx, MERGE_A)
                p3 = projected_atoms(w, a, lx)
                if p3 is None:
                    raise FileNotFoundError(f"wrinkle {w} has no 3D geometry (see data/README.md)")
                if p3[2] > 0.5:
                    raise ValueError(f"wrinkle {w}: 3D atoms {p3[2]:.2f} A from the table's points")
                images = lambda p, shift: np.vstack([p, p + shift, p - shift])  # noqa: E731
                inside = lambda p: p[(p[:, 0] > s.x.min() - EDGE_A) & (p[:, 0] < s.x.max() + EDGE_A)]  # noqa: E731,B023
                self.slot[w] = len(base)
                base.append(a); per.append(inside(images(a, np.array([lx, 0]))))
                p3s.append(inside(images(p3[0], np.array([lx, 0, 0])))); lxs.append(lx); lys.append(p3[1])

        def pad(arrays, fill):
            out = np.full((len(arrays), max(map(len, arrays)), *arrays[0].shape[1:]), fill, np.float32)
            for k, v in enumerate(arrays):
                out[k, :len(v)] = v
            return out

        a0, mask = pad(base, 0.0), pad([np.ones(len(a)) for a in base], 0.0)
        for k, a in enumerate(base):
            a0[k, len(a):] = a[0]
        centre = torch.tensor([self.x_mean.item(), self.y_mean.item()])
        norm = lambda p: ((torch.tensor(p) - centre) / self.L).to(self.device)  # noqa: E731
        length = lambda v: (torch.tensor(v, dtype=torch.float32) / self.L).to(self.device)  # noqa: E731
        self.atoms, self.atoms0, self.mask0 = norm(pad(per, 1e4)), norm(a0), torch.tensor(mask, device=self.device)
        self.atoms3, self.y3 = norm(pad([p[:, [0, 2]] for p in p3s], 1e4)), length(pad([p[:, 1] for p in p3s], 0.0))
        self.lx, self.ly3 = length(lxs), length(lys)
        logn = -np.log(lys) + np.mean(np.log(lys))
        self.logn3 = torch.tensor(np.repeat(logn[:, None], self.y3.shape[1], 1), dtype=torch.float32, device=self.device)

    def constants(self):
        return {k: getattr(self, k).tolist() for k in ("x_mean", "y_mean", "L", "alpha_mean", "alpha_std", "phi_mean", "phi_std")}


# ---------------------------------------------------------------------------------------------------- evaluation
def held_out_points(data):
    """Held-out x, z (A), wrinkle ids, atom flag g, grid mask, and the true pot, Ex, Ey (CPU tensors)."""
    te = data.te
    x = (te["x"].cpu() * data.L + data.x_mean).squeeze(1)
    z = (te["y"].cpu() * data.L + data.y_mean).squeeze(1)
    return (x, z, te["w"].cpu().squeeze(1), te["g"].cpu().squeeze(1), te["grid"].cpu().bool().squeeze(1),
            {k: data.raw_te[k].squeeze(1) for k in ("pot", "Ex", "Ey")})


def predict(model, data, x, y, a):
    """pot (V), Ex, Ey (V/A) at normalised points, on the CPU."""
    pot, E = [], []
    for s in range(0, len(x), CHUNK):
        sl = slice(s, s + CHUNK)
        E.append(torch.cat(field(model, x[sl], y[sl], a[sl]), 1).cpu())
        with torch.no_grad():
            pot.append(model(x[sl], y[sl], a[sl]).cpu())
    E = torch.cat(E) * data.phi_std / data.L
    return {"pot": torch.cat(pot) * data.phi_std + data.phi_mean, "Ex": E[:, :1], "Ey": E[:, 1:]}


def model_at(model, data, rows, X, Z):
    """pot (V), Ex, Ey (V/A) at points (X, Z) (A, any array shape) of one held-out wrinkle (rows: its row mask)."""
    norm = lambda v, mean: ((torch.tensor(np.array(v), dtype=torch.float32).reshape(-1, 1) - mean) / data.L).to(data.device)  # noqa: E731
    x, z = norm(X, data.x_mean), norm(Z, data.y_mean)
    a = data.te["a"][rows.to(data.device)][:1].expand(len(x), -1)
    return {k: v.reshape(np.shape(X)).numpy() for k, v in predict(model, data, x, z, a).items()}


def evaluate(model, data, out, title="BEMO"):
    """Held-out errors on the label points in physical units, and the run's figures."""
    from pinn import plots
    p = predict(model, data, data.te["x"], data.te["y"], data.te["a"])
    _, _, w, _, grid, true = held_out_points(data)
    pot, E = p["pot"][grid, 0], torch.cat([p["Ex"], p["Ey"]], 1)[grid]
    pot_t, E_t = true["pot"][grid], torch.stack([true["Ex"], true["Ey"]], 1)[grid]
    w, d = w[grid], data.raw_te["d_atom"][grid, 0]
    rms = lambda v: v.square().mean().sqrt().item()  # noqa: E731
    rel = lambda m: (((E[m] - E_t[m]) ** 2).sum() / (E_t[m] ** 2).sum()).sqrt().item()  # noqa: E731
    res = {"field_rel_err": rel(slice(None)), "phi_rmse_V": rms(pot - pot_t), "phi_rmse_V_constant": rms(pot_t - data.phi_mean),
           "field_rel_err_per_wrinkle": {int(i): rel(w == i) for i in w.unique()}, "by_d_atom": {}}
    print(f"{title}, held-out: phi {res['phi_rmse_V']:.4f} V, field relative error {res['field_rel_err']:.3f}")
    for lo, hi in BANDS:
        b = (d >= lo) & (d < hi)
        if b.any():
            v = res["by_d_atom"][f"{lo}-{hi}"] = dict(rows=int(b.sum()), phi_rmse_V=rms(pot[b] - pot_t[b]),
                                                      phi_rmse_V_constant=rms(pot_t[b] - pot_t[b].mean()), field_rel_err=rel(b))
            print(f"  {lo}-{hi} A from the atoms: phi {v['phi_rmse_V']:.4f} V (spread {v['phi_rmse_V_constant']:.4f}), "
                  f"field relative error {v['field_rel_err']:.3f}, {v['rows']:,} rows")
    plots.plot_scatter([(pot_t, pot, r"$\phi$ (V)"), (E_t[:, 0], E[:, 0], r"$E_x$ (V/Å)"), (E_t[:, 1], E[:, 1], r"$E_y$ (V/Å)")], out, title)
    plots.plot_metrics(res, out, title)
    plots.plot_wrinkles(model, data, out, title)
    return res


# ------------------------------------------------------------------------------------------------------ training
def train(data, out, steps2=5000, batch2=16384, lr=1e-3, lam_phi=3000.0, eval_every=250, far_lstsq_ridge=1e-7,
          far_lstsq_steps=1.0, far_lstsq_seed=0, **model_kw):
    """Fit the far field exactly, freeze it, then train the near-field network on phi with Adam. Every batch draws the
    training wrinkles equally often (their row counts differ ~5x). lam_phi scales the loss. model_kw: see BEMO."""
    model = BEMO(data, far_lstsq_seed=far_lstsq_seed, **model_kw)
    fit_far_field(model, data, seed=far_lstsq_seed, ridge=far_lstsq_ridge, steps=far_lstsq_steps)
    tr, te = data.tr, data.te
    loss_phi = lambda d, i: ((model(d["x"][i], d["y"][i], d["a"][i]) - d["phi"][i]) ** 2 * d["grid"][i]).sum()  # noqa: E731
    order = torch.argsort(tr["w"][:, 0])
    _, count = torch.unique_consecutive(tr["w"][order, 0], return_counts=True)
    start = torch.cumsum(count, 0) - count
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    hist = {"phi": [], "test_phi": [], "test_step": []}
    for step in range(steps2):
        k = torch.randint(0, len(count), (batch2,), device=data.device)            # a wrinkle per row, then a row of it
        i = order[start[k] + (torch.rand(batch2, device=data.device) * count[k]).long()]
        opt.zero_grad()
        loss = loss_phi(tr, i) / tr["grid"][i].sum()
        (lam_phi * loss).backward(); opt.step()
        hist["phi"].append(loss.item())
        if step % eval_every == 0 or step == steps2 - 1:
            with torch.no_grad():
                held = sum(loss_phi(te, slice(s, s + CHUNK)).item() for s in range(0, len(te["x"]), CHUNK)) / te["grid"].sum().item()
            hist["test_phi"].append(held); hist["test_step"].append(step)
            print(f"step {step:5d}  phi loss {loss.item():.5f} | held-out {held:.5f}", flush=True)
    torch.save(model.state_dict(), Path(out) / "stage2.pt")
    return model, hist


REMOVED = ("activation", "atom_width", "balance_dbands", "far_field_from", "far_lstsq_plateau", "far_lstsq_poly", "far_qp_from", "far_quad",
           "far_smear", "point_curv")


def load_run(run):
    """(model, data, train table, held-out table, config) of a finished run folder. Runs of earlier model
    variants, which this code cannot rebuild, are refused."""
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text()); kw = cfg["kwargs"]
    other = [k for k in REMOVED if kw.get(k)] + [k for k in ("shape_modes", "atom_weights", "min_d_atom") if cfg.get(k)]
    if kw.get("model_type", "harmonic_3dy_curv3") != "harmonic_3dy_curv3" or "far_lstsq" not in kw or other:
        raise ValueError(f"{run}: a model variant this code no longer has ({kw.get('model_type')}, {other})")
    tables = load_split(extra_labels=cfg.get("extra_labels") or (), only_recipe=cfg.get("only_recipe"),
                        cv_fold=None if cfg.get("cv_fold") is None else (cfg["cv_fold"], cfg.get("cv_folds", 5)))
    data = Data(*tables)
    model = BEMO(data, kw["width"], kw["n_hidden_layers"], kw.get("r_c", 4.0), kw["far_lstsq"], kw.get("far_lstsq_ens", 1),
                 kw.get("far_lstsq_seed", 0))
    state = torch.load(run / "stage2.pt", map_location=data.device)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("g_out.")})   # g_out: unused output of older runs
    return model, data, *tables, cfg


class Tee:
    """Copy everything written to a stream into a log file too."""
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s); self.fh.write(s); self.fh.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def tee_log(path):
    fh = open(path, "a", buffering=1)
    sys.stdout, sys.stderr = Tee(sys.stdout, fh), Tee(sys.stderr, fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run folder")
    ap.add_argument("--extra-labels", nargs="*", default=[], metavar="RECIPE=TABLE", help="label tables of another DFT recipe (load_split)")
    ap.add_argument("--only-recipe", metavar="RECIPE", help="train and test on this recipe's labels only, e.g. diffuse")
    ap.add_argument("--cv-fold", type=int, metavar="K", help="hold out fold K of --cv-folds instead of the bundle's split")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a keyword of train() or BEMO, e.g. steps2=500")
    ap.add_argument("--quick", action="store_true", help="a tiny far field and 100 steps: does it run")
    a = ap.parse_args()
    if a.extra_labels and not a.only_recipe:
        ap.error("--extra-labels needs --only-recipe: labels of different recipes are not mixed")
    kw = dict(width=16, n_hidden_layers=3, r_c=4.0, far_lstsq=1200, far_lstsq_ens=5)      # recorded, so load_run can rebuild it
    kw.update(dict(far_lstsq=100, far_lstsq_ens=2, steps2=100) if a.quick else {})
    kw.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tee_log(out / "train.log")
    (out / "config.json").write_text(json.dumps({**vars(a), "kwargs": kw, "device": DEVICE}, indent=1))
    t0 = time.time()
    data = Data(*load_split(extra_labels=a.extra_labels, only_recipe=a.only_recipe,
                            cv_fold=None if a.cv_fold is None else (a.cv_fold, a.cv_folds)))
    for name, d in (("train", data.tr), ("held-out", data.te)):
        print(f"{name}: {len(d['x']):,} rows, {len(d['w'].unique())} wrinkles", flush=True)
    torch.manual_seed(a.seed)
    model, hist = train(data, out, **kw)
    from pinn.plots import plot_history
    plot_history(hist, out)
    res = {**evaluate(model, data, out), "normalisation": data.constants(), "seconds": time.time() - t0}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    (out / "history.json").write_text(json.dumps(hist))
    print(f"[{res['seconds']:.0f} s] -> {out}")


if __name__ == "__main__":
    main()
