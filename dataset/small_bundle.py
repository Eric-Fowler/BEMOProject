"""Collect your own DFT labels in the layout of data/wrinkle_dft, so the model can train on them (set BEMO_DATA to the result).

    python dataset/small_bundle.py data/small      # reads cells/, labels/, manifest.json, pinn/ -> data/small/bundle/
"""
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import export_share as es  # noqa: E402

runs = Path(sys.argv[1]).resolve()
out = runs / "bundle"
shutil.rmtree(out, ignore_errors=True)
cells = {m["name"]: m for m in json.loads((runs / "manifest.json").read_text())}
rows = es.export_set(runs, out, "md", "labels/*", training=True, fields=False, manifests=cells)
es.assign_splits(rows)
es.export_pinn_table(runs, out, rows)
with open(out / "manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=es.COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
shutil.copy2(Path(es.__file__).with_name("share_load.py"), out / "load.py")
print(f"{len(rows)} frames -> {out.relative_to(Path.cwd())}")
