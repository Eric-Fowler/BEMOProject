"""Geometry of the graphene sheet in the (x, z) cross-section, from one frame's atom points (A, periodic in x)."""
import numpy as np


def merge_close(a, lx, r):
    """Points (n, 2) with every pair closer than r (periodic in x with period lx) replaced by its midpoint."""
    a, keep = a.copy(), np.ones(len(a), bool)
    for i in range(len(a)):
        if not keep[i]:
            continue
        dx = a[i + 1:, 0] - a[i, 0]; dx -= lx * np.round(dx / lx)
        j = np.flatnonzero(keep[i + 1:] & (np.hypot(dx, a[i + 1:, 1] - a[i, 1]) < r))
        if len(j):
            k = i + 1 + j[0]; a[i] = [a[i, 0] + dx[j[0]] / 2, (a[i, 1] + a[k, 1]) / 2]; keep[k] = False
    return a[keep]


def sheet_curve(xz, lx):
    """Ordered curve points (C, 2), arc weights ds (C,), normalised arc position t (C,) and unit normals (C, 2) of one
    wrinkle from its atom points xz (A, any frame; periodic in x with period lx)."""
    from wrinkle_detection.shape_features import closed_curve
    top = int(np.argmax(xz[:, 1]))
    c, _ = closed_curve(np.c_[xz[:, 0], np.zeros(len(xz)), xz[:, 1]], (lx, 1.0, 1.0))
    c = c + [xz[top, 0], xz[:, 1].min()]                 # back to the input frame (closed_curve: apex x = 0, z_min = 0)
    seg = np.hypot(*np.diff(c, axis=0).T)                # C segments; c[C] = c[0] + (lx, 0)
    s = np.r_[0.0, np.cumsum(seg)[:-1]]
    ds = 0.5 * (seg + np.roll(seg, 1))
    prv = np.vstack([c[-2:-1] - [lx, 0.0], c[:-2]])      # point j-1 for j = 0..C-1 (periodic); point j+1 is c[1:]
    tng = c[1:] - prv                                    # central difference
    tng = tng / np.linalg.norm(tng, axis=1, keepdims=True)
    return c[:-1], ds, s / seg.sum(), np.c_[-tng[:, 1], tng[:, 0]]


def atom_curvature(xz, lx, smooth=2.0):
    """Signed curvature (1/A) at each point of xz (one wrinkle's merged atom points), in the order of xz: the tangent
    angle along the ordered sheet, differentiated and smoothed with a periodic Gaussian of width `smooth` A of arc.
    Positive where the sheet bends like the apex of an arch. A walk that jumps between collapsed loop walls (step > 2 A)
    gives a spurious turn there, spread over ~smooth."""
    c, ds, _, nrm = sheet_curve(np.asarray(xz, np.float64), lx)
    tng = np.c_[nrm[:, 1], -nrm[:, 0]]                     # normal n = (-t_z, t_x)  ->  t = (n_z, -n_x)
    th = np.arctan2(tng[:, 1], tng[:, 0])
    seg = np.r_[np.hypot(*np.diff(c, axis=0).T), np.hypot(c[0, 0] + lx - c[-1, 0], c[0, 1] - c[-1, 1])]
    s = np.r_[0.0, np.cumsum(seg)[:-1]]
    total = seg.sum()
    dth = np.angle(np.exp(1j * (np.roll(th, -1) - th)))   # turn to the next point (periodic), wrapped to (-pi, pi]
    k_raw = -dth / np.maximum(seg, 1e-6)                    # per segment, at its midpoint
    mid = s + seg / 2
    d = mid[None, :] - s[:, None]; d -= total * np.round(d / total)
    w = np.exp(-d ** 2 / (2 * smooth ** 2)) * seg[None, :]
    k = (w * k_raw[None, :]).sum(1) / w.sum(1)
    # back to the order of xz: for each input point, its curve point
    dx = c[:, None, 0] - xz[None, :, 0]; dx -= lx * np.round(dx / lx)
    return k[np.hypot(dx, c[:, None, 1] - xz[None, :, 1]).argmin(0)]


def arc_step_frame(a, lx, s=3.0):
    """Per atom (a: (n, 2) merged atom points): unit normal to the concave side and |curvature| (1/A), from
    Gaussian-weighted (width s) neighbour moments and a weighted quadratic fit in the local frame. The potential step
    across the sheet is measured along this normal (step_points)."""
    dx = a[None, :, 0] - a[:, None, 0]; dx -= lx * np.round(dx / lx); dz = a[None, :, 1] - a[:, None, 1]
    d2 = dx ** 2 + dz ** 2; np.fill_diagonal(d2, np.inf); w = np.exp(-d2 / (2 * s * s))
    cxx, cxz, czz = (w * dx * dx).sum(1), (w * dx * dz).sum(1), (w * dz * dz).sum(1)
    th = 0.5 * np.arctan2(2 * cxz, cxx - czz); t = np.c_[np.cos(th), np.sin(th)]; n = np.c_[-t[:, 1], t[:, 0]]
    xp = dx * t[:, :1] + dz * t[:, 1:]; zp = dx * n[:, :1] + dz * n[:, 1:]
    kap = np.zeros(len(a))
    for i in range(len(a)):
        m = w[i] > 1e-3
        kap[i] = 2 * np.polyfit(xp[i][m], zp[i][m], 2, w=np.sqrt(w[i][m]))[0] if m.sum() >= 4 else 0.0
    return n * np.where(kap >= 0, 1.0, -1.0)[:, None], np.abs(kap)


def measured_steps(a, lx, points, phi, h=3.0):
    """The potential step across the sheet at every atom: phi(r + h n) - phi(r - h n), n towards the concave side, phi
    interpolated linearly between the label points (n, 2) near the sheet. Only atoms with no other wall within h - 0.3 A
    of either point. -> (index into a, inner points, outer points, steps, |curvature|)"""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    n, kap = arc_step_frame(a, lx)
    interp = LinearNDInterpolator(np.vstack([points, points + [lx, 0], points - [lx, 0]]), np.r_[phi, phi, phi])
    tree = cKDTree(np.vstack([a, a + [lx, 0], a - [lx, 0]]))
    wrap = lambda q: np.c_[(q[:, 0] + lx / 2) % lx - lx / 2, q[:, 1]]  # noqa: E731  (table frame: x in -lx/2..lx/2)
    inner, outer = wrap(a + h * n), wrap(a - h * n)
    step = interp(inner) - interp(outer)
    ok = np.flatnonzero((tree.query(inner)[0] > h - 0.3) & (tree.query(outer)[0] > h - 0.3) & np.isfinite(step))
    return ok, inner[ok], outer[ok], step[ok], kap[ok]
