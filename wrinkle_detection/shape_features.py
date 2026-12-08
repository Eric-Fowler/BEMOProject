"""Order the atoms along the sheet (closed_curve) and describe the cross-section by Fourier coefficients (features, reconstruct)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `from <stage> import ...`
from wrinkle_detection.compare_wrinkle_fits import approximate, parameterize  # noqa: E402
from dataset.export_pinn import order_along_sheet, project_atoms     # noqa: E402

N_MODES = 16    # 16 modes: <= 0.2 A on cells with arc < 150 A; collapsed loops (arc 150-260 A) up to ~1.5 A


def _lengths(cell) -> np.ndarray:
    L = np.asarray(cell, float)
    return np.diag(L) if L.ndim == 2 else L


def closed_curve(pos: np.ndarray, cell) -> tuple[np.ndarray, float]:
    """Ordered (x, z) cross-section over one period in the PINN frame, last point = first + (Lx, 0); largest step."""
    L = _lengths(cell)
    xz = project_atoms(pos, L)
    top = int(np.argmax(xz[:, 1]))
    xz[:, 0] = np.mod(xz[:, 0] - xz[top, 0] + L[0] / 2, L[0])          # apex at Lx/2 for the walk
    walk, big = order_along_sheet(xz, L[0])
    if walk[-1, 0] < walk[0, 0]:     # the greedy walk went left across the periodic edge (ties on a flat start): flip it
        walk = np.vstack([walk[:1], walk[:0:-1] + [L[0], 0.0]])
    curve = np.vstack([walk, walk[0] + [L[0], 0.0]])
    return curve - [L[0] / 2, pos[:, 2].min()], big


def fourier(curve: np.ndarray, n_modes: int = N_MODES, query=None):
    """approximate(..., "Fourier") of compare_wrinkle_fits on the closed curve: (curve at query t, coefficients (K+1, 2))."""
    t = parameterize(curve)
    q = np.linspace(0, 1, 2001) if query is None else query
    pred, _, rec = approximate(t, curve, q, "Fourier", 2 * (3 + 2 * n_modes))
    return pred, np.array(rec["real"]) + 1j * np.array(rec["imag"])     # columns: x, z


def features(pos: np.ndarray, cell, n_modes: int = N_MODES) -> dict:
    L = _lengths(cell)
    curve, big = closed_curve(pos, L)
    arc = float(np.sum(np.hypot(*np.diff(curve, axis=0).T)))
    _, c = fourier(curve, n_modes)
    out = dict(shape_arc_A=round(arc, 3), shape_excess=round(arc / L[0] - 1, 5), shape_walk_max_step_A=round(big, 3),
               shape_x_start_A=round(float(curve[0, 0]), 4), shape_z_start_A=round(float(curve[0, 1]), 4))
    rec, _ = fourier(curve, n_modes, np.linspace(0, 1, 4000, endpoint=False))
    out["shape_fit_err_A"] = round(float(np.min(np.hypot(*(curve[:-1, None] - rec[None]).transpose(2, 0, 1)), 1).max()), 3)
    for j, ch in enumerate("xz"):
        for k in range(n_modes + 1):
            out[f"shape_{ch}re{k}"] = round(float(c[k, j].real), 5)
            out[f"shape_{ch}im{k}"] = round(float(c[k, j].imag), 5)
    return out


def columns(n_modes: int = N_MODES) -> list:
    return (["shape_arc_A", "shape_excess", "shape_walk_max_step_A", "shape_fit_err_A", "shape_x_start_A", "shape_z_start_A"]
            + [f"shape_{ch}{p}{k}" for ch in "xz" for k in range(n_modes + 1) for p in ("re", "im")])


def reconstruct(f: dict, lx: float, n: int = 512, n_modes: int = N_MODES) -> np.ndarray:
    """Curve (n x 2, PINN frame) from the features: start + t*(Lx, 0) + c_0 + sum_k 2 Re(c_k exp(2 pi i k t))."""
    t = np.arange(n) / n
    out = np.c_[f["shape_x_start_A"] + t * lx, np.full(n, f["shape_z_start_A"])]
    for j, ch in enumerate("xz"):
        for k in range(n_modes + 1):
            ck = f[f"shape_{ch}re{k}"] + 1j * f[f"shape_{ch}im{k}"]
            out[:, j] += ck.real if k == 0 else 2 * np.real(ck * np.exp(2j * np.pi * k * t))
    return out
