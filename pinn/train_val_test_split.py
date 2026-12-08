"""The train / held-out tables: the bundle's split, or cross-validation folds.

    train, held_out = load_split(extra_labels=["diffuse=data/pinn/fidelity/tall_diffuse.csv.gz"], only_recipe="diffuse", cv_fold=(0, 5))
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / os.environ.get("BEMO_DATA", "data/wrinkle_dft")      # the DFT data: the paper's, or your own small set


COLUMNS = ["x", "z", "wrinkle", "height", "width", "area", "pot", "Ex", "Ey", "g"]     # what pinn/training.py uses

# The bundle's labels use the dzp basis. The same cell labelled with another recipe gets the id RECIPE_OFFSET * recipe + id.
RECIPES = ("dzp", "diffuse", "pw400")
RECIPE_OFFSET = 10000


def base_wrinkle(w):
    """The bundle (dzp) wrinkle id of a wrinkle id, and its recipe index: (w % RECIPE_OFFSET, w // RECIPE_OFFSET)."""
    return w % RECIPE_OFFSET, w // RECIPE_OFFSET


def extra_cells(spec, data=None):
    """{twin wrinkle id: the side table's JSON cell (name, cell, natoms, dV3_eV, dipole_gpaw_eA, ...)} for a spec
    "<recipe>=<table>"; and the side table's own {local id: twin id}."""
    recipe, path = spec.split("=", 1)
    r = RECIPES.index(recipe)
    if r == 0:
        raise ValueError("the bundle already holds the dzp labels")
    path = Path(path)
    data = Path(data or BUNDLE)
    base = {c["name"]: c["wrinkle"] for c in json.loads((data / "pinn" / "pinn_dataset.json").read_text())["cells"]}
    side = json.loads(path.with_name(path.name.replace(".csv.gz", ".json").replace(".csv", ".json")).read_text())["cells"]
    missing = [c["name"] for c in side if c["name"] not in base]
    if missing:
        raise ValueError(f"{spec}: cells not in the bundle: {missing[:5]}")
    new = {c["wrinkle"]: RECIPE_OFFSET * r + base[c["name"]] for c in side}
    return {new[c["wrinkle"]]: c for c in side}, new


def read_extra_labels(spec, data=None):
    """(table, {wrinkle id: side-json cell}) for one extra label table, spec = "<recipe>=<path to .csv.gz>" (an
    export_pinn.py table of cells that are in the bundle; its .json sidecar next to it). Only the columns training uses."""
    import numpy as np
    import pandas as pd
    cells, new = extra_cells(spec, data)
    cols = COLUMNS + ["d_atom"]
    df = pd.read_csv(spec.split("=", 1)[1], usecols=cols, dtype={c: np.float32 for c in cols if c != "wrinkle"})
    df["wrinkle"] = df.wrinkle.map(new)
    df["recipe"] = np.float32(RECIPES.index(spec.split("=", 1)[0]))
    return df, cells


def load_split(data=None, extra_labels=(), only_recipe=None, cv_fold=None):
    """(train, held_out) DataFrames with the columns COLUMNS plus d_atom (distance to the nearest atom, A), Lx, Ly (cell
    periods, A) and grid (1 on label points; atom rows, g = 1, carry no label). data: the bundle's folder.
    extra_labels: "<recipe>=<table>" specs: cells of the bundle labelled with another DFT recipe, added as more wrinkles
    (read_extra_labels) on the same side as the original. only_recipe: keep that recipe's rows only.
    cv_fold: (k, n): instead of the bundle's split, hold out fold k of n, dealt per data source (wrinkle_sources)."""
    import numpy as np
    import pandas as pd
    data = Path(data or BUNDLE)
    if not (data / "load.py").exists():
        raise FileNotFoundError(f"no data at {data} (see data/README.md)")
    sys.path.insert(0, str(data))
    import load                                         # the bundle's own loader (dataset/share_load.py)
    cols = COLUMNS + ["d_atom"]
    df = pd.read_csv(data / "pinn" / "pinn_dataset.csv.gz", usecols=cols, dtype={c: np.float32 for c in cols if c != "wrinkle"})
    cells = {c["wrinkle"]: c for c in json.loads((data / "pinn" / "pinn_dataset.json").read_text())["cells"]}
    parts = [df.assign(recipe=np.float32(0))]
    for spec in extra_labels:
        extra, more = read_extra_labels(spec, data)
        parts.append(extra); cells.update(more)
    df = pd.concat(parts, ignore_index=True)
    df["grid"] = (df.g == 0).astype(np.float32)
    for k, j in (("Lx", 0), ("Ly", 1)):
        df[k] = df.wrinkle.map({w: c["cell"][j] for w, c in cells.items()}).astype(np.float32)
    if only_recipe is not None:
        df = df[df.recipe == RECIPES.index(only_recipe)]
    base = df.wrinkle % RECIPE_OFFSET
    if cv_fold is None:
        split = base.map(load.wrinkle_features().split)
        return tuple(df[split == s].reset_index(drop=True) for s in ("train", "val"))
    k, n_folds = cv_fold
    src = wrinkle_sources(data).source.reindex(np.sort(base.unique())).fillna("?")
    fold, rng = {}, np.random.default_rng(0)
    for _, grp in sorted(src.groupby(src)):
        fold.update({int(w): i % n_folds for i, w in enumerate(rng.permutation(grp.index.to_numpy()))})
    held = base.map(fold) == k
    return df[~held].reset_index(drop=True), df[held].reset_index(drop=True)


SOURCES = ("MD tall", "MD standard", "synthetic, paper orient.", "synthetic, MD orient.")


def wrinkle_sources(data=None):
    """Where each bundle wrinkle comes from: DataFrame indexed by wrinkle id with cell (name), split, origin, geometry
    (md_snapshot | as_built | relaxed ...), source (one of SOURCES, else origin + geometry state), orientation ("MD": 2 atoms
    per projected point, Ly 4.27 A, k = 6; "paper": 1 atom per point, Ly 2.46 A, k = 9) and label ("cell, source, as
    built / MD snapshot") for plot titles. MD tall = the A/B/D MD campaigns (md_run set; wrinkles 37-75 A high, 100 A
    cells), MD standard = d000-d015 (wrinkles up to 40 A, 60 A cells)."""
    import pandas as pd
    data = Path(data or BUNDLE)
    m = pd.read_csv(data / "manifest.csv").dropna(subset=["pinn_wrinkle"])
    m["wrinkle"] = m.pinn_wrinkle.astype(int)
    paper = m.cell_y_A < 3.0
    m["orientation"] = paper.map({True: "paper", False: "MD"})
    src = m.origin + ", " + m.geometry_state                                   # fallback for new kinds (relaxed, ...)
    md = (m.origin == "md") & (m.geometry_state == "md_snapshot")
    src[md] = "MD " + m.md_run[md].notna().map({True: "tall", False: "standard"})    # tall: the A/B/D MD campaigns
    syn = (m.origin == "synthetic") & (m.geometry_state == "as_built")
    src[syn] = "synthetic, " + m.orientation[syn] + " orient."
    m["source"] = src
    state = m.geometry_state.str.replace("_", " ").replace({"md snapshot": "MD snapshot"})
    noise = m.noise_A.fillna(0)
    m["label"] = m.cell + " (" + m.source + "; " + state + (noise > 0).map({True: ", ", False: ""}) \
        + noise.map(lambda v: f"noise {v:.3f} A" if v > 0 else "") + ")"
    return m.set_index("wrinkle")[["cell", "split", "origin", "geometry_state", "source", "orientation", "label"]]

