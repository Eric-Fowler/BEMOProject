#!/usr/bin/env python3
"""Select atom regions of a LAMMPS text trajectory, in a GUI or by command line, and export them (.extxyz, .csv, .json).

    python wrinkle_detection/geometry.py dump.lammpstrj --carbon-type 1 --carbon-only
    python wrinkle_detection/geometry.py dump.lammpstrj --no-gui --carbon-type 1 --carbon-only --bounds 100 130 0 75 -20 50 --output crest
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import BinaryIO, Sequence

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("NumPy is required. Install: conda install -c conda-forge numpy") from exc

VERSION = "1.0.0"
ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn
Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi
Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn
Nh Fl Mc Lv Ts Og""".split())
COORD_COLUMNS = {
    "x": ("x", "y", "z"), "xs": ("xs", "ys", "zs"),
    "xu": ("xu", "yu", "zu"), "xsu": ("xsu", "ysu", "zsu"),
}


class DumpError(ValueError):
    """Invalid/unsupported dump or ambiguous selection configuration."""


def read_line(stream: BinaryIO, context: str) -> str:
    line = stream.readline()
    if not line:
        raise DumpError(f"Unexpected end of file while reading {context}.")
    try:
        return line.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise DumpError("Expected an uncompressed UTF-8/ASCII text dump, not binary data.") from exc


def expect(stream: BinaryIO, value: str) -> str:
    line = read_line(stream, value)
    if line != value:
        raise DumpError(f"Expected {value!r}, found {line!r}.")
    return line


@dataclass(frozen=True)
class FrameIndex:
    offset: int
    timestep: int
    natoms: int
    units: str | None


@dataclass
class Frame:
    index: int
    timestep: int
    ids: np.ndarray
    types: np.ndarray  # 0 means the dump did not contain a type column.
    elements: np.ndarray  # Original element labels; empty when absent.
    positions: np.ndarray  # Cartesian angstroms, in original dump origin/images.
    cell: np.ndarray  # Cell vectors as rows, in angstroms.
    origin: np.ndarray
    pbc: tuple[bool, bool, bool] | None
    boundary_flags: tuple[str, ...]
    coordinate_kind: str
    units: str | None
    length_scale: float


def parse_box(header: str, rows: Sequence[Sequence[float]]):
    """Return row-vector cell, origin, PBC, and original boundary labels."""
    tokens = header.split()[3:]
    flags = tuple(t for t in tokens if len(t) == 2 and set(t) <= set("pfsm"))
    if len(flags) not in (0, 3):
        raise DumpError(f"Unrecognized boundary flags: {header}")
    pbc = tuple(t == "pp" for t in flags) if flags else None
    box = np.asarray(rows, dtype=float)
    if not np.isfinite(box).all():
        raise DumpError("The simulation box contains nonfinite numbers.")
    if tokens[:2] == ["abc", "origin"]:
        if box.shape != (3, 4):
            raise DumpError("General triclinic boxes require three rows of four numbers.")
        cell, origin = box[:, :3].copy(), box[:, 3].copy()
    elif tokens[:3] == ["xy", "xz", "yz"]:
        if box.shape != (3, 3):
            raise DumpError("Restricted triclinic boxes require three rows of three numbers.")
        xy, xz, yz = box[:, 2]
        xlo = box[0, 0] - min(0., xy, xz, xy + xz)
        xhi = box[0, 1] - max(0., xy, xz, xy + xz)
        ylo = box[1, 0] - min(0., yz)
        yhi = box[1, 1] - max(0., yz)
        origin = np.array([xlo, ylo, box[2, 0]])
        cell = np.array([[xhi - xlo, 0., 0.],
                         [xy, yhi - ylo, 0.],
                         [xz, yz, box[2, 1] - box[2, 0]]])
        if np.any(np.diag(cell) <= 0):
            raise DumpError("Invalid triclinic box lengths.")
    else:
        if box.shape != (3, 2) or any(t not in flags for t in tokens):
            raise DumpError(f"Unsupported BOX BOUNDS format: {header}")
        origin = box[:, 0].copy()
        lengths = box[:, 1] - box[:, 0]
        if np.any(lengths <= 0):
            raise DumpError("Box upper bounds must exceed lower bounds.")
        cell = np.diag(lengths)
    sign, logdet = np.linalg.slogdet(cell)
    if sign <= 0 or not np.isfinite(logdet):
        raise DumpError("Cell must be nonsingular and right-handed.")
    return cell, origin, pbc, flags


class DumpTrajectory:
    """Index a static text dump once, then read individual frames on demand."""

    def __init__(self, filename: str | Path):
        self.path = Path(filename).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if self.path.suffix.lower() in {".gz", ".bz2", ".xz", ".zst", ".bin"}:
            raise DumpError("Decompress/convert this file to a plain-text atom/custom dump first.")
        stat = self.path.stat()
        self.fingerprint = (stat.st_size, stat.st_mtime_ns)
        self.frames: list[FrameIndex] = []
        units = None
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                line = raw.strip()
                if not line:
                    continue
                if line == b"ITEM: UNITS":
                    units = read_line(stream, "unit style")
                    continue
                if line == b"ITEM: TIME":
                    read_line(stream, "physical time")  # Timestep is kept, not guessed as ps.
                    continue
                if line != b"ITEM: TIMESTEP":
                    raise DumpError(f"Unexpected text at byte {offset}: {line[:90]!r}.")
                step = int(read_line(stream, "timestep"))
                expect(stream, "ITEM: NUMBER OF ATOMS")
                n = int(read_line(stream, "atom count"))
                if n < 0:
                    raise DumpError("Atom count cannot be negative.")
                header = read_line(stream, "box header")
                if not header.startswith("ITEM: BOX BOUNDS"):
                    raise DumpError(f"Expected BOX BOUNDS, found {header!r}.")
                for _ in range(3):
                    read_line(stream, "box bounds")
                header = read_line(stream, "atom header")
                if not header.startswith("ITEM: ATOMS "):
                    raise DumpError(f"Expected an atom/custom dump, found {header!r}.")
                for row in range(n):
                    raw = stream.readline()
                    if not raw.strip() or raw.lstrip().startswith(b"ITEM:"):
                        raise DumpError(f"Incomplete frame at timestep {step}, atom row {row + 1}/{n}.")
                self.frames.append(FrameIndex(offset, step, n, units))
        self._check_unchanged()
        if not self.frames:
            raise DumpError("No atom frames were found in this file.")

    def __len__(self) -> int:
        return len(self.frames)

    def _check_unchanged(self):
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.fingerprint:
            raise DumpError("The trajectory changed after/during indexing. Reopen a completed file.")

    def frame_for_timestep(self, timestep: int) -> int:
        hits = [i for i, entry in enumerate(self.frames) if entry.timestep == timestep]
        if len(hits) != 1:
            raise DumpError(f"Timestep {timestep} has {len(hits)} matches; use --frame for ambiguous steps.")
        return hits[0]

    def read(self, index: int = 0, *, coords: str = "auto",
             length_scale: float | None = None) -> Frame:
        self._check_unchanged()
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise DumpError(f"Frame index must be in [0, {len(self) - 1}], or a valid negative index.")
        entry = self.frames[index]
        if length_scale is None and entry.units not in (None, "real", "metal"):
            raise DumpError(f"Dump declares units={entry.units!r}; supply --length-scale ANGSTROM_PER_UNIT.")
        scale = 1. if length_scale is None else float(length_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise DumpError("--length-scale must be positive and finite.")
        with self.path.open("rb") as stream:
            stream.seek(entry.offset)
            expect(stream, "ITEM: TIMESTEP")
            step = int(read_line(stream, "timestep"))
            expect(stream, "ITEM: NUMBER OF ATOMS")
            n = int(read_line(stream, "atom count"))
            box_header = read_line(stream, "box header")
            box_rows = [list(map(float, read_line(stream, "box row").split())) for _ in range(3)]
            cell, origin, pbc, flags = parse_box(box_header, box_rows)
            header = read_line(stream, "atom columns").split()
            columns = header[2:]
            if header[:2] != ["ITEM:", "ATOMS"] or len(set(columns)) != len(columns):
                raise DumpError("Invalid or duplicate atom column names.")
            col = {name: i for i, name in enumerate(columns)}
            if "id" not in col:
                raise DumpError("An 'id' column is required: row order is NOT a stable atom identity.")
            if "type" not in col and "element" not in col:
                raise DumpError("Include 'type' or 'element' in the atom dump for species identification.")
            if coords not in ("auto", *COORD_COLUMNS):
                raise DumpError(f"Unknown coordinate convention {coords!r}.")
            candidates = list(COORD_COLUMNS) if coords == "auto" else [coords]
            kind = next((k for k in candidates if all(c in col for c in COORD_COLUMNS[k])), None)
            if kind is None:
                raise DumpError(f"No complete {coords!r} coordinate triplet in: {' '.join(columns)}")
            cidx = [col[c] for c in COORD_COLUMNS[kind]]
            ids = np.empty(n, dtype=np.int64)
            types = np.zeros(n, dtype=np.int64)
            xyz = np.empty((n, 3), dtype=float)
            elements = [""] * n
            for row in range(n):
                values = read_line(stream, f"atom {row + 1}").split()
                if len(values) != len(columns):
                    raise DumpError(f"Frame {index}, row {row + 1}: expected {len(columns)} columns, got {len(values)}.")
                try:
                    ids[row] = int(values[col["id"]])
                    if "type" in col:
                        types[row] = int(values[col["type"]])
                    if "element" in col:
                        elements[row] = values[col["element"]]
                    xyz[row] = [float(values[j]) for j in cidx]
                except (ValueError, OverflowError) as exc:
                    raise DumpError(f"Invalid ID/type/coordinate in frame {index}, atom row {row + 1}. Numeric types are required.") from exc
        if np.any(ids <= 0) or len(np.unique(ids)) != n:
            raise DumpError("Atom IDs must be positive, unique 64-bit integers within each frame.")
        if "type" in col and np.any(types <= 0):
            raise DumpError("Atom types must be positive integers.")
        if kind in ("xs", "xsu"):
            xyz = origin + xyz @ cell
        xyz, cell, origin = xyz * scale, cell * scale, origin * scale
        if not all(np.isfinite(a).all() for a in (xyz, cell, origin)):
            raise DumpError("Coordinates or converted box contain nonfinite values.")
        order = np.argsort(ids)
        self._check_unchanged()
        return Frame(index, step, ids[order], types[order], np.asarray(elements)[order],
                     xyz[order], cell, origin, pbc, flags, kind, entry.units, scale)


def parse_type_map(values: Sequence[str]) -> dict[int, str]:
    mapping = {}
    for token in values:
        try:
            key, symbol = token.split(":")
            key = int(key)
        except ValueError as exc:
            raise DumpError(f"Use type mappings such as 1:C 2:Mo 3:S; got {token!r}.") from exc
        if key <= 0 or symbol not in ELEMENTS:
            raise DumpError(f"Invalid type/element mapping: {token!r}.")
        if key in mapping and mapping[key] != symbol:
            raise DumpError(f"Conflicting mappings for type {key}.")
        mapping[key] = symbol
    return mapping


def resolve_elements(frame: Frame, mapping: dict[int, str]) -> np.ndarray:
    """Recognize explicit element labels or an explicit type map; never guess."""
    symbols = np.full(len(frame.ids), "", dtype="U2")
    for label in np.unique(frame.elements):
        if label in ELEMENTS:
            symbols[frame.elements == label] = label
    for atom_type, symbol in mapping.items():
        mask = frame.types == atom_type
        if np.any(mask & (symbols != "") & (symbols != symbol)):
            raise DumpError(f"Type {atom_type}:{symbol} conflicts with the dump's element column.")
        symbols[mask] = symbol
    return symbols


def bounds_mask(positions: np.ndarray, bounds: Sequence[float]) -> np.ndarray:
    b = np.asarray(bounds, dtype=float)
    if b.shape != (6,) or np.isnan(b).any():
        raise DumpError("Bounds require six numbers: xmin xmax ymin ymax zmin zmax.")
    lo, hi = b[::2], b[1::2]
    if np.any(lo > hi):
        raise DumpError("Every lower bound must be <= its upper bound. Periodic wraparound bounds are not supported.")
    return np.all((positions >= lo) & (positions <= hi), axis=1)


def read_ids(filename: str | Path) -> set[int]:
    """Read an exported JSON/CSV or a whitespace/comma-separated plain ID list."""
    path = Path(filename).expanduser()
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("atom_ids"), list):
            raise DumpError("Selection JSON must have an 'atom_ids' list.")
        values = data["atom_ids"]
    elif path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if "id" not in (reader.fieldnames or []):
                raise DumpError("Selection CSV requires an 'id' column.")
            values = [r["id"] for r in reader]
    else:
        text = "\n".join(line.split("#", 1)[0] for line in path.read_text(encoding="utf-8").splitlines())
        values = text.replace(",", " ").split()
    result = set()
    for value in values:
        # Do not accept floating-point IDs or bools from JSON.
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise DumpError("Atom IDs must be integers, not floats or booleans.")
        v = int(value)
        if not 0 < v <= np.iinfo(np.int64).max:
            raise DumpError("Atom IDs must be positive signed 64-bit integers.")
        result.add(v)
    if not result:
        raise DumpError("The atom-ID file contains no IDs.")
    return result


class RegionModel:
    """Selection logic shared by GUI, command line, and importable Python API."""

    def __init__(self, trajectory: DumpTrajectory, *, frame: int = 0,
                 mapping: dict[int, str] | None = None, carbon_only: bool = False,
                 coords: str = "auto", length_scale: float | None = None):
        self.trajectory = trajectory
        self.mapping = parse_type_map([f"{k}:{v}" for k, v in (mapping or {}).items()])
        self.carbon_only = carbon_only
        self.coords = coords
        self.length_scale = length_scale
        self.selected_ids: set[int] = set()
        self.history: list[dict] = []
        self.set_frame(frame)

    def set_frame(self, index: int):
        frame = self.trajectory.read(index, coords=self.coords, length_scale=self.length_scale)
        symbols = resolve_elements(frame, self.mapping)
        if self.carbon_only and self.selected_ids:
            changed = np.isin(frame.ids, list(self.selected_ids)) & (symbols != "C")
            if changed.any():
                raise DumpError("A tracked atom is no longer identified as carbon. Check types/mapping before changing frames.")
        self.frame, self.symbols = frame, symbols

    def visible_mask(self) -> np.ndarray:
        return self.symbols == "C" if self.carbon_only else np.ones(len(self.frame.ids), dtype=bool)

    def selected_mask(self) -> np.ndarray:
        return np.isin(self.frame.ids, list(self.selected_ids))

    def missing_ids(self) -> set[int]:
        return self.selected_ids - set(map(int, self.frame.ids))

    def configure(self, mapping: dict[int, str], carbon_only: bool):
        mapping = parse_type_map([f"{k}:{v}" for k, v in mapping.items()])
        symbols = resolve_elements(self.frame, mapping)
        self.mapping, self.symbols, self.carbon_only = dict(mapping), symbols, carbon_only
        if carbon_only:
            # Hidden atoms cannot accidentally leak into an export.
            noncarbon = set(map(int, self.frame.ids[symbols != "C"]))
            self.selected_ids -= noncarbon
        self.history.append({"action": "configure", "frame": self.frame.index,
                             "type_map": self.mapping.copy(), "carbon_only": carbon_only})

    def apply_mask(self, mask: np.ndarray, mode: str = "Replace", operation: dict | None = None):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.frame.ids.shape:
            raise DumpError("Selection mask shape must match the current frame.")
        chosen = set(map(int, self.frame.ids[mask & self.visible_mask()]))
        if mode == "Replace":
            self.selected_ids = chosen
        elif mode == "Add":
            self.selected_ids |= chosen
        elif mode == "Subtract":
            self.selected_ids -= chosen
        elif mode == "Intersect":
            self.selected_ids &= chosen
        else:
            raise DumpError(f"Unknown selection operation {mode!r}.")
        self.history.append({"action": "select", "mode": mode, "frame": self.frame.index,
                             "timestep": self.frame.timestep, **(operation or {})})

    def select_ids(self, ids: set[int]):
        missing = ids - set(map(int, self.frame.ids))
        if missing:
            raise DumpError(f"{len(missing)} requested IDs are absent from this frame (examples: {sorted(missing)[:5]}).")
        mask = np.isin(self.frame.ids, list(ids))
        if np.any(mask & ~self.visible_mask()):
            raise DumpError("The ID selection contains noncarbon/unmapped atoms while carbon-only is enabled.")
        self.apply_mask(mask, operation={"kind": "atom_ids"})


def output_paths(prefix: str | Path) -> list[Path]:
    base = Path(prefix).expanduser()
    if base.suffix.lower() in {".extxyz", ".csv", ".json"}:
        base = base.with_suffix("")
    return [Path(str(base) + ext) for ext in (".extxyz", ".csv", ".json")]


def export_selection(model: RegionModel, prefix: str | Path, *, vacuum: float = 8.,
                     overwrite: bool = False) -> list[Path]:
    """Write a finite-cluster geometry plus exact original coordinates and IDs."""
    model.trajectory._check_unchanged()
    if not np.isfinite(vacuum) or vacuum <= 0:
        raise DumpError("Vacuum must be a positive, finite number of angstroms.")
    if model.missing_ids():
        raise DumpError("Some tracked atom IDs are missing from this frame; export refused rather than silently dropping them.")
    mask = model.selected_mask()
    if not mask.any():
        raise DumpError("No atoms selected. Draw a selection, use bounds/IDs, or choose Select visible.")
    if np.any(mask & ~model.visible_mask()):
        raise DumpError("Selection contains hidden atoms; reselect the visible atoms before export.")
    symbols = model.symbols[mask]
    if np.any(symbols == ""):
        unknown = np.unique(model.frame.types[mask][symbols == ""]).tolist()
        raise DumpError(f"Selected atoms have unmapped elements (types {unknown}); supply --type-map or edit the GUI mapping.")
    frame = model.frame
    original = frame.positions[mask]
    lo, hi = original.min(axis=0), original.max(axis=0)
    shift = vacuum - lo
    positions = original + shift
    cell = np.diag(hi - lo + 2. * vacuum)
    ids, types = frame.ids[mask], frame.types[mask]
    paths = output_paths(prefix)
    if model.trajectory.path in [p.resolve() for p in paths]:
        raise DumpError("An output path would overwrite the source trajectory.")
    occupied = [str(p) for p in paths if p.exists()]
    if occupied and not overwrite:
        raise FileExistsError("Output already exists: " + ", ".join(occupied) + ". Use another name or --overwrite.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    notes = [
        "Finite nonperiodic geometry candidate, not a validated DFT input model.",
        "No passivation, relaxation, charge/spin choice, embedding, or image stitching was performed.",
        "CSV positions retain the source origin/images; extxyz positions have a rigid translation only.",
        "lammps_id is a string property in extxyz to preserve 64-bit IDs in other readers.",
        "Selection bbox encloses selected atoms; it is NOT an exact replacement for a lasso/compound selection.",
    ]
    # Conservative review warning; not an algorithm for recognizing a stitched patch.
    fractional = (original - frame.origin) @ np.linalg.inv(frame.cell)
    spans = np.ptp(fractional, axis=0)
    if frame.pbc is not None and any(p and s > .5 for p, s in zip(frame.pbc, spans)):
        notes.append("Selection spans over half a periodic cell direction. Inspect for split periodic images before DFT.")
    if frame.coordinate_kind in ("xu", "xsu"):
        notes.append("Unwrapped coordinates were used; this alone does not guarantee a connected periodic patch.")
    if frame.units is None:
        notes.append("Input had no UNITS tag. The length conversion is a user assumption, not verified from the dump.")
    metadata = {
        "schema": "lammpstrj-region-v1", "tool_version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(model.trajectory.path),
        "source_size_bytes": model.trajectory.fingerprint[0],
        "source_mtime_ns": model.trajectory.fingerprint[1],
        "frame_index": frame.index, "timestep": frame.timestep,
        "atom_ids": list(map(int, ids)), "number_of_atoms": len(ids),
        "elements": list(map(str, symbols)), "type_map": model.mapping,
        "carbon_only": model.carbon_only, "coordinate_kind": frame.coordinate_kind,
        "dump_units": frame.units, "angstrom_per_input_length_unit": frame.length_scale,
        "original_cell_angstrom": frame.cell.tolist(),
        "original_origin_angstrom": frame.origin.tolist(),
        "original_pbc": list(frame.pbc) if frame.pbc is not None else None,
        "original_boundary_flags": list(frame.boundary_flags),
        "selection_bbox_angstrom": np.column_stack((lo, hi)).ravel().tolist(),
        "export_cell_angstrom": cell.tolist(), "export_pbc": [False, False, False],
        "export_translation_angstrom": shift.tolist(), "vacuum_per_side_angstrom": vacuum,
        "selection_history": model.history, "notes": notes,
    }
    # Serialize metadata before opening any output, so invalid metadata cannot
    # leave a partly written bundle. Default exclusive writes never replace files.
    json_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    mode = "w" if overwrite else "x"
    created = []
    try:
        with paths[0].open(mode, encoding="utf-8") as stream:
            created.append(paths[0])
            lattice = " ".join(f"{v:.16g}" for v in cell.ravel())
            stream.write(f"{len(ids)}\n")
            stream.write(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:lammps_id:S:1:lammps_type:I:1 '
                         f'pbc="F F F" timestep={frame.timestep} frame_index={frame.index}\n')
            for symbol, xyz, atom_id, atom_type in zip(symbols, positions, ids, types):
                stream.write(f"{symbol} " + " ".join(f"{v:.16g}" for v in xyz)
                             + f" {int(atom_id)} {int(atom_type)}\n")
        with paths[1].open(mode, newline="", encoding="utf-8") as stream:
            created.append(paths[1])
            writer = csv.writer(stream)
            writer.writerow(["id", "type", "element", "x_A", "y_A", "z_A",
                             "export_x_A", "export_y_A", "export_z_A"])
            for atom_id, atom_type, symbol, src, dst in zip(ids, types, symbols, original, positions):
                writer.writerow([int(atom_id), int(atom_type), symbol, *src, *dst])
        with paths[2].open(mode, encoding="utf-8") as stream:
            created.append(paths[2])
            stream.write(json_text)
    except Exception:
        if not overwrite:
            for path in created:
                path.unlink(missing_ok=True)
        raise
    return paths


def finite_bounds_for_json(bounds):
    return [float(x) if np.isfinite(x) else None for x in bounds]


def sync_tk_canvas_on_map(canvas):
    """Keep the embedded raster at the widget's actual size after DPI updates."""
    widget = canvas.get_tk_widget()

    def on_map(event):
        def resized():
            if widget.winfo_exists():
                widget.event_generate("<Configure>", width=widget.winfo_width(),
                                      height=widget.winfo_height())
        widget.after_idle(resized)

    widget.bind("<Map>", on_map, add="+")


class RegionGUI:
    """Tk UI; imported GUI dependencies are deliberately kept out of CLI mode."""

    def __init__(self, root, model: RegionModel, *, output: str = "selection", vacuum: float = 8.):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.widgets import RectangleSelector, LassoSelector

        self.tk, self.ttk, self.root, self.model = tk, ttk, root, model
        self.projections = [(0, 1), (0, 2), (1, 2)]
        self.selectors = []
        self.scatter, self.highlight = [], []
        root.title("LAMMPS region picker | finite DFT geometry candidates")
        root.geometry("1380x920")
        root.minsize(1040, 760)
        self.file_label = tk.StringVar()
        self.status = tk.StringVar()
        self.summary = tk.StringVar()
        self.frame_var = tk.StringVar(value=str(model.frame.index))
        self.map_var = tk.StringVar(value=" ".join(f"{k}:{v}" for k, v in sorted(model.mapping.items())))
        self.carbon_var = tk.BooleanVar(value=model.carbon_only)
        self.tool_var = tk.StringVar(value="Rectangle")
        self.mode_var = tk.StringVar(value="Replace")
        self.equal_var = tk.BooleanVar(value=False)
        self.output_var = tk.StringVar(value=output)
        self.vacuum_var = tk.StringVar(value=str(vacuum))
        self.bound_vars = [tk.StringVar() for _ in range(6)]

        top = ttk.Frame(root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Button(top, text="Open trajectory...", command=self.open_file).pack(side="left")
        ttk.Label(top, textvariable=self.file_label).pack(side="left", padx=12)
        ttk.Label(root, textvariable=self.summary, padding=(10, 0)).pack(anchor="w")

        row = ttk.Frame(root, padding=(10, 5)); row.pack(fill="x")
        ttk.Label(row, text="Frame (0-based)").pack(side="left")
        self.spin = ttk.Spinbox(row, from_=0, to=len(model.trajectory)-1,
                               textvariable=self.frame_var, width=8, command=self.go_frame)
        self.spin.pack(side="left", padx=5)
        self.spin.bind("<Return>", lambda e: self.go_frame())
        ttk.Button(row, text="Go", command=self.go_frame).pack(side="left")
        ttk.Button(row, text="Previous", command=lambda: self.step_frame(-1)).pack(side="left", padx=(10, 2))
        ttk.Button(row, text="Next", command=lambda: self.step_frame(1)).pack(side="left")
        ttk.Label(row, text="Selection follows IDs across frames.").pack(side="left", padx=14)
        ttk.Button(row, text="Load IDs...", command=self.load_ids).pack(side="right")

        row = ttk.Frame(root, padding=(10, 5)); row.pack(fill="x")
        ttk.Label(row, text="Type map (e.g. 1:C 2:Mo 3:S)").pack(side="left")
        entry = ttk.Entry(row, textvariable=self.map_var, width=32)
        entry.pack(side="left", padx=5)
        entry.bind("<Return>", lambda e: self.apply_config())
        ttk.Button(row, text="Apply map", command=self.apply_config).pack(side="left")
        ttk.Checkbutton(row, text="Carbon only (display + select)", variable=self.carbon_var,
                        command=self.apply_config).pack(side="left", padx=14)
        ttk.Checkbutton(row, text="Equal axis scale", variable=self.equal_var,
                        command=lambda: self.redraw(True)).pack(side="left")

        row = ttk.Frame(root, padding=(10, 5)); row.pack(fill="x")
        ttk.Label(row, text="Tool").pack(side="left")
        tool = ttk.Combobox(row, textvariable=self.tool_var, values=["Rectangle", "Lasso", "Navigate"],
                            state="readonly", width=12)
        tool.pack(side="left", padx=5)
        tool.bind("<<ComboboxSelected>>", lambda e: self.set_tool())
        ttk.Label(row, text="Operation").pack(side="left", padx=(12, 0))
        ttk.Combobox(row, textvariable=self.mode_var, values=["Replace", "Add", "Subtract", "Intersect"],
                     state="readonly", width=12).pack(side="left", padx=5)
        ttk.Button(row, text="Select visible", command=self.select_visible).pack(side="left", padx=(14, 4))
        ttk.Button(row, text="Clear", command=self.clear).pack(side="left")
        ttk.Button(row, text="Fit view", command=lambda: self.redraw(True)).pack(side="left", padx=5)
        ttk.Button(row, text="3D preview", command=self.preview_3d).pack(side="left")

        row = ttk.Frame(root, padding=(10, 5)); row.pack(fill="x")
        ttk.Label(row, text="Bounds (A; blank = unrestricted)").pack(side="left")
        for label, var in zip(["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"], self.bound_vars):
            ttk.Label(row, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(row, textvariable=var, width=8).pack(side="left")
        ttk.Button(row, text="Apply bounds", command=self.apply_bounds).pack(side="left", padx=10)

        # Keep bottom controls available when the main plotting pane expands.
        bottom = ttk.Frame(root, padding=10); bottom.pack(side="bottom", fill="x")
        ttk.Label(bottom, text="Output prefix").pack(side="left")
        ttk.Entry(bottom, textvariable=self.output_var, width=42).pack(side="left", padx=5)
        ttk.Button(bottom, text="Browse...", command=self.choose_output).pack(side="left")
        ttk.Label(bottom, text="Vacuum per side (A)").pack(side="left", padx=(15, 5))
        ttk.Entry(bottom, textvariable=self.vacuum_var, width=6).pack(side="left")
        ttk.Button(bottom, text="Export selected", command=self.export).pack(side="right")
        ttk.Label(root, textvariable=self.status, padding=(10, 4), wraplength=1250).pack(side="bottom", fill="x")
        ttk.Label(root, text="Drag in a view; Intersect in another to restrict depth. Navigate + toolbar for zoom/pan. "
                            "Default axes are independently scaled. Export does not stitch images or passivate edges.",
                  padding=(10, 3), wraplength=1300).pack(side="bottom", fill="x")

        plots = ttk.Frame(root); plots.pack(fill="both", expand=True)
        self.figure = Figure(figsize=(12, 7), layout="constrained")
        self.axes = list(self.figure.subplots(3, 1))
        self.canvas = FigureCanvasTkAgg(self.figure, master=plots)
        sync_tk_canvas_on_map(self.canvas)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plots, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        for ax, (u, v) in zip(self.axes, self.projections):
            self.scatter.append(ax.scatter([], [], s=6, alpha=.45, label="Visible atoms"))
            self.highlight.append(ax.scatter([], [], s=22, marker="x", linewidths=1., label="Selected atoms"))
            ax.set_xlabel(f"{'xyz'[u]} (angstrom)")
            ax.set_ylabel(f"{'xyz'[v]} (angstrom)")
            ax.set_title(f"{'xyz'[u].upper()}{'xyz'[v].upper()} projection", fontsize=10, loc="left")
            rectangle = RectangleSelector(ax, lambda a, b, uv=(u, v): self.on_rectangle(a, b, uv),
                                          useblit=True, button=[1], minspanx=3, minspany=3,
                                          spancoords="pixels", interactive=False)
            lasso = LassoSelector(ax, lambda verts, uv=(u, v): self.on_lasso(verts, uv),
                                  useblit=True, button=[1])
            self.selectors.append((rectangle, lasso))
        self.axes[0].legend(loc="upper right", fontsize=8)
        self.set_tool()
        self.redraw(True)
        root.protocol("WM_DELETE_WINDOW", root.destroy)

    def error(self, exc):
        from tkinter import messagebox
        messagebox.showerror("Region picker", str(exc), parent=self.root)

    def redraw(self, fit=False, message=""):
        model, frame = self.model, self.model.frame
        visible, selected = model.visible_mask(), model.selected_mask()
        self.file_label.set(model.trajectory.path.name)
        self.frame_var.set(str(frame.index))
        groups = []
        for t in np.unique(frame.types):
            mask = frame.types == t
            names = sorted(set(model.symbols[mask]) - {""})
            label = "/".join(names) or "unmapped"
            groups.append(f"type {t}={label}: {int(mask.sum()):,}")
        self.summary.set(f"{len(model.trajectory):,} frames | step {frame.timestep:,} | "
                         f"{len(frame.ids):,} atoms | coords={frame.coordinate_kind} | " + "   ".join(groups))
        for ax, bg, fg, (u, v) in zip(self.axes, self.scatter, self.highlight, self.projections):
            bg.set_offsets(frame.positions[visible][:, [u, v]])
            fg.set_offsets(frame.positions[selected][:, [u, v]])
            ax.set_aspect("equal" if self.equal_var.get() else "auto", adjustable="box")
            if fit:
                points = frame.positions[visible][:, [u, v]]
                if len(points):
                    low, high = points.min(axis=0), points.max(axis=0)
                    pad = np.maximum((high - low) * .035, .5)
                    ax.set_xlim(low[0]-pad[0], high[0]+pad[0])
                    ax.set_ylim(low[1]-pad[1], high[1]+pad[1])
                else:
                    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        for pair in self.selectors:
            for selector in pair:
                selector.clear()
        if fit:
            self.toolbar.update()
        count = int(selected.sum())
        text = f"Visible {int(visible.sum()):,} | Selected {count:,}"
        missing = model.missing_ids()
        if missing:
            text += f" | WARNING: {len(missing)} tracked IDs absent; export blocked"
        if count:
            extent = np.ptp(frame.positions[selected], axis=0)
            text += " | Selected extents (A): " + ", ".join(f"{a}={v:.3f}" for a, v in zip("xyz", extent))
        elif model.carbon_only and not visible.any():
            text += " | No carbon recognized: enter its type mapping, e.g. 1:C, and Apply map."
        if message:
            text += " | " + message
        self.status.set(text)
        self.canvas.draw_idle()

    def set_tool(self):
        tool = self.tool_var.get()
        if tool != "Navigate" and self.toolbar.mode:
            if "pan" in str(self.toolbar.mode).lower():
                self.toolbar.pan()
            elif "zoom" in str(self.toolbar.mode).lower():
                self.toolbar.zoom()
        for rectangle, lasso in self.selectors:
            rectangle.set_active(tool == "Rectangle")
            lasso.set_active(tool == "Lasso")

    def on_rectangle(self, start, end, uv):
        if self.toolbar.mode or any(x is None for x in (start.xdata, start.ydata, end.xdata, end.ydata)):
            return
        lo = np.minimum([start.xdata, start.ydata], [end.xdata, end.ydata])
        hi = np.maximum([start.xdata, start.ydata], [end.xdata, end.ydata])
        pts = self.model.frame.positions[:, list(uv)]
        mask = np.all((pts >= lo) & (pts <= hi), axis=1)
        self.model.apply_mask(mask, self.mode_var.get(), {"kind": "rectangle", "axes": list(uv),
                                                        "minimum": lo.tolist(), "maximum": hi.tolist()})
        # Defer selector cleanup until its release handler has returned.
        self.root.after_idle(self.redraw)

    def on_lasso(self, vertices, uv):
        if self.toolbar.mode or len(vertices) < 3:
            return
        from matplotlib.path import Path as MplPath
        pts = self.model.frame.positions[:, list(uv)]
        mask = MplPath(vertices).contains_points(pts)
        self.model.apply_mask(mask, self.mode_var.get(), {"kind": "lasso", "axes": list(uv),
                                                        "vertices": np.asarray(vertices).tolist()})
        self.root.after_idle(self.redraw)

    def apply_config(self):
        try:
            self.model.configure(parse_type_map(self.map_var.get().split()), self.carbon_var.get())
            self.redraw(True)
        except (ValueError, OSError) as exc:
            self.carbon_var.set(self.model.carbon_only)
            self.error(exc)

    def go_frame(self):
        try:
            self.model.set_frame(int(self.frame_var.get()))
            self.redraw(True)
        except (ValueError, OSError) as exc:
            self.frame_var.set(str(self.model.frame.index))
            self.error(exc)

    def step_frame(self, delta):
        target = self.model.frame.index + delta
        if 0 <= target < len(self.model.trajectory):
            self.frame_var.set(str(target))
            self.go_frame()

    def apply_bounds(self):
        try:
            bounds = [float(v.get()) if v.get().strip() else (-np.inf if i % 2 == 0 else np.inf)
                      for i, v in enumerate(self.bound_vars)]
            self.model.apply_mask(bounds_mask(self.model.frame.positions, bounds), self.mode_var.get(),
                                  {"kind": "bounds", "bounds": finite_bounds_for_json(bounds)})
            self.redraw()
        except ValueError as exc:
            self.error(exc)

    def select_visible(self):
        self.model.apply_mask(self.model.visible_mask(), operation={"kind": "all_visible"})
        self.redraw()

    def clear(self):
        self.model.apply_mask(np.zeros(len(self.model.frame.ids), dtype=bool), operation={"kind": "clear"})
        self.redraw()

    def load_ids(self):
        from tkinter import filedialog
        filename = filedialog.askopenfilename(parent=self.root, title="Load exact atom IDs (JSON/CSV/TXT)")
        if filename:
            try:
                self.model.select_ids(read_ids(filename))
                self.redraw(message="Loaded exact IDs; no spatial box was replayed.")
            except (ValueError, OSError) as exc:
                self.error(exc)

    def open_file(self):
        from tkinter import filedialog, messagebox
        if self.model.selected_ids and not messagebox.askyesno("Open another trajectory",
                "Opening another file clears the current selection. Continue?", parent=self.root):
            return
        filename = filedialog.askopenfilename(parent=self.root, title="Open completed LAMMPS text dump")
        if not filename:
            return
        try:
            self.root.config(cursor="watch"); self.root.update_idletasks()
            trajectory = DumpTrajectory(filename)
            replacement = RegionModel(trajectory, mapping=self.model.mapping,
                                      carbon_only=self.model.carbon_only, coords=self.model.coords,
                                      length_scale=self.model.length_scale)
            self.model = replacement
            self.spin.config(to=len(trajectory)-1)
            self.redraw(True, "Reusing the displayed type map: verify it for this file.")
        except (ValueError, OSError) as exc:
            self.error(exc)
        finally:
            self.root.config(cursor="")

    def choose_output(self):
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(parent=self.root, title="Choose output PREFIX (three files will be written)",
                                               initialfile=Path(self.output_var.get()).name)
        if filename:
            self.output_var.set(filename)

    def export(self):
        from tkinter import messagebox
        try:
            prefix = self.output_var.get().strip()
            if not prefix:
                raise DumpError("Choose an output prefix first.")
            paths = output_paths(prefix)
            existing = [str(p) for p in paths if p.exists()]
            overwrite = False
            if existing:
                overwrite = messagebox.askyesno("Replace existing output?", "Replace these files?\n" + "\n".join(existing), parent=self.root)
                if not overwrite:
                    return
            count = len(self.model.selected_ids)
            if not messagebox.askyesno("Export finite geometry candidate",
                    f"Export {count:,} selected atoms?\n\nThis creates a NONPERIODIC cluster with vacuum.\n"
                    "No edge passivation, image stitching, or DFT validation is performed.\n"
                    "Inspect periodic seams, edges, and patch size before running DFT.", parent=self.root):
                return
            paths = export_selection(self.model, prefix, vacuum=float(self.vacuum_var.get()), overwrite=overwrite)
            self.redraw(message=f"Exported {len(self.model.selected_ids):,} atoms to {paths[0].name} + CSV + JSON.")
            print("Exported:\n" + "\n".join(str(p.resolve()) for p in paths), flush=True)
        except (ValueError, OSError) as exc:
            self.error(exc)

    def preview_3d(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        window = self.tk.Toplevel(self.root)
        window.title(f"Read-only 3D preview | frame {self.model.frame.index}, step {self.model.frame.timestep}")
        window.geometry("1000x760")
        figure = Figure(figsize=(9, 7), layout="constrained")
        ax = figure.add_subplot(111, projection="3d")
        xyz = self.model.frame.positions
        visible, selected = self.model.visible_mask(), self.model.selected_mask()
        points = xyz[visible]
        if len(points):
            ax.scatter(*points.T, s=4, alpha=.2)
            ax.set_box_aspect(np.maximum(np.ptp(points, axis=0), 1.))
        if selected.any():
            ax.scatter(*xyz[selected].T, s=15, marker="x")
        for axis, setter in zip("xyz", [ax.set_xlabel, ax.set_ylabel, ax.set_zlabel]):
            setter(f"{axis} (angstrom)")
        ax.set_title("Rotate with the mouse. Select/edit in the linked 2D views.")
        canvas = FigureCanvasTkAgg(figure, master=window)
        sync_tk_canvas_on_map(canvas)
        toolbar = NavigationToolbar2Tk(canvas, window, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        window._plot_refs = (figure, canvas, toolbar)  # Keep interactive objects alive.


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     epilog="Export is a finite nonperiodic geometry candidate, not a ready-validated DFT model.")
    parser.add_argument("filename", nargs="?", help="Uncompressed atom/custom text dump; omit to open a file chooser")
    parser.add_argument("--version", action="version", version=VERSION)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--frame", type=int, default=0, help="Zero-based frame index; negative values count from the end")
    group.add_argument("--timestep", type=int, help="Choose an exact, uniquely occurring LAMMPS timestep")
    parser.add_argument("--carbon-only", action="store_true", help="Only display/select/export recognized carbon")
    parser.add_argument("--carbon-type", type=int, nargs="+", default=[], metavar="TYPE", help="One or more type numbers mapped to C")
    parser.add_argument("--type-map", nargs="+", default=[], metavar="TYPE:ELEMENT", help="Explicit mappings, e.g. 1:C 2:Mo 3:S")
    parser.add_argument("--coords", choices=["auto", *COORD_COLUMNS], default="auto", help="Coordinate columns; auto prefers x, xs, xu, then xsu")
    parser.add_argument("--length-scale", type=float, help="Angstroms per input distance unit; default 1, only automatic for real/metal or absent UNITS")
    parser.add_argument("--list-frames", action="store_true", help="Print frame indices/timesteps/counts and exit without a GUI")
    parser.add_argument("--no-gui", action="store_true", help="Extract a selection and exit without importing GUI libraries")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--bounds", nargs=6, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"), help="Cartesian bounds in angstroms")
    select.add_argument("--ids-from", help="Reuse IDs from an exported JSON, CSV, or a plain integer-ID list")
    select.add_argument("--select-all", action="store_true", help="Explicitly select all eligible atoms")
    parser.add_argument("--output", default="selection", help="Output prefix, with optional directory (GUI: editable)")
    parser.add_argument("--vacuum", type=float, default=8., help="Finite-cluster vacuum on EACH side in angstroms; not a convergence claim")
    parser.add_argument("--overwrite", action="store_true", help="Permit replacing export files in --no-gui mode; GUI always asks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    root = None
    try:
        if (args.no_gui or args.list_frames) and not args.filename:
            parser.error("A filename is required for --no-gui/--list-frames.")
        if args.no_gui and not args.list_frames and not (args.bounds is not None or args.ids_from or args.select_all):
            parser.error("--no-gui requires --bounds, --ids-from, or --select-all; a whole-system export is never implicit.")
        mapping = parse_type_map([*args.type_map, *(f"{t}:C" for t in args.carbon_type)])
        if not args.no_gui and not args.list_frames:
            try:
                import tkinter as tk
                from tkinter import filedialog
                import matplotlib  # noqa: F401
                root = tk.Tk(); root.withdraw()
            except ImportError as exc:
                raise DumpError("GUI dependencies missing. Install: conda install -c conda-forge numpy matplotlib tk") from exc
            except tk.TclError as exc:
                raise DumpError("Cannot open a graphical display. Use a desktop/WSLg/X forwarding, or use --no-gui. " + str(exc)) from exc
            if not args.filename:
                args.filename = filedialog.askopenfilename(parent=root, title="Open completed LAMMPS text dump")
                if not args.filename:
                    return 0
        print(f"Indexing {args.filename} (one scan, not loading all frames)...", file=sys.stderr, flush=True)
        trajectory = DumpTrajectory(args.filename)
        print(f"Found {len(trajectory):,} frames.", file=sys.stderr)
        if args.list_frames:
            print("frame\ttimestep\tnatoms\tdump_units")
            for i, entry in enumerate(trajectory.frames):
                print(f"{i}\t{entry.timestep}\t{entry.natoms}\t{entry.units or 'unspecified'}")
            return 0
        frame_index = trajectory.frame_for_timestep(args.timestep) if args.timestep is not None else args.frame
        model = RegionModel(trajectory, frame=frame_index, mapping=mapping,
                            carbon_only=args.carbon_only, coords=args.coords, length_scale=args.length_scale)
        if model.frame.units is None:
            print(f"Length conversion: {model.frame.length_scale:g} angstrom/input unit. No UNITS tag; verify against your LAMMPS input.", file=sys.stderr)
        print(f"Frame {model.frame.index}, step {model.frame.timestep}: {len(model.frame.ids):,} atoms; "
              f"{int((model.symbols == 'C').sum()):,} identified as carbon; coords={model.frame.coordinate_kind}.", file=sys.stderr)
        if args.bounds is not None:
            model.apply_mask(bounds_mask(model.frame.positions, args.bounds),
                             operation={"kind": "bounds", "bounds": finite_bounds_for_json(args.bounds)})
        elif args.ids_from:
            model.select_ids(read_ids(args.ids_from))
        elif args.select_all:
            model.apply_mask(model.visible_mask(), operation={"kind": "all_visible"})
        if args.no_gui:
            paths = export_selection(model, args.output, vacuum=args.vacuum, overwrite=args.overwrite)
            print(f"Exported {len(model.selected_ids):,} atoms as a finite nonperiodic geometry candidate:")
            for path in paths:
                print(path.resolve())
            print("Review edge treatment, periodic images, vacuum convergence, and system size before DFT.", file=sys.stderr)
        else:
            gui = RegionGUI(root, model, output=args.output, vacuum=args.vacuum)
            root._region_picker = gui
            root.deiconify()
            root.mainloop()
        return 0
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
