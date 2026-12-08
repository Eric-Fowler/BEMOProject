"""Carbon and Mo coordinates of the last trajectory frame -> CSV.

    python wrinkle_detection/height_threshold/data_preprocessing.py
"""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]          # repo root
DEFAULT_INPUT = ROOT / 'data' / 'md' / 'wrinkle_130nm.lammpstrj'


def extract_last_frame(path):
    """Return final-frame metadata and C/Mo rows as (atom_id, x, y, z).

    Scan once to locate the final frame, then parse only that frame. A
    truncated final frame raises an error rather than returning older data.
    Column positions are taken from the dump header, not assumed.
    """
    with Path(path).open('r', encoding='utf-8') as stream:
        last_offset = None
        for line in iter(stream.readline, ''):
            if line.strip() == 'ITEM: TIMESTEP':
                last_offset = stream.tell()
        if last_offset is None:
            raise ValueError('No timestep found in trajectory')
        stream.seek(last_offset)
        timestep = int(stream.readline())
        if stream.readline().strip() != 'ITEM: NUMBER OF ATOMS':
            raise ValueError('Missing atom count header')
        atom_count = int(stream.readline())
        box_header = stream.readline().strip()
        if not box_header.startswith('ITEM: BOX BOUNDS'):
            raise ValueError('Missing box bounds header')
        bounds = [list(map(float, stream.readline().split())) for _ in range(3)]
        if any(len(row) != 2 for row in bounds):
            raise ValueError('Expected an orthogonal box with two bounds per axis')
        header = stream.readline().split()
        if header[:2] != ['ITEM:', 'ATOMS']:
            raise ValueError('Missing atom column header')
        columns = header[2:]
        required = ['id', 'type', 'x', 'y', 'z']
        if not set(required).issubset(columns):
            raise ValueError('Expected id, type, x, y, z columns (unscaled coordinates)')
        index = {name: columns.index(name) for name in required}
        layers = {'carbon': [], 'molybdenum': []}
        type_to_layer = {1: 'carbon', 2: 'molybdenum'}
        seen = set()
        for row_number in range(atom_count):
            row = stream.readline().split()
            if len(row) != len(columns):
                raise ValueError(f'Incomplete/malformed final frame at atom {row_number + 1}')
            atom_id, atom_type = int(row[index['id']]), int(row[index['type']])
            if atom_id in seen:
                raise ValueError(f'Duplicate atom ID: {atom_id}')
            seen.add(atom_id)
            xyz = tuple(float(row[index[axis]]) for axis in ('x', 'y', 'z'))
            if not all(math.isfinite(value) for value in xyz):
                raise ValueError(f'Non-finite coordinates for atom {atom_id}')
            if atom_type in type_to_layer:
                layers[type_to_layer[atom_type]].append((atom_id,) + xyz)
        for name, rows in layers.items():
            if not rows:
                raise ValueError(f'No {name} atoms in final frame')
            rows.sort(key=lambda row: row[0])
    metadata = dict(source=str(path), timestep=timestep,
                    total_atoms=atom_count, coordinate_units='angstrom',
                    box_header=box_header, box_bounds=bounds,
                    atom_types={'carbon': 1, 'molybdenum': 2},
                    extracted_counts={name: len(rows) for name, rows in layers.items()})
    return metadata, layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'wrinkles' / 'detection' / 'preprocessed')
    args = parser.parse_args()
    metadata, layers = extract_last_frame(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f'{args.input.stem}_step{metadata["timestep"]}'
    for name, rows in layers.items():
        destination = args.output_dir / f'{prefix}_{name}.csv'
        with destination.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['atom_id', 'x', 'y', 'z'])
            writer.writerows(rows)
        print(f'{name}: {len(rows)} atoms -> {destination.name}')
    (args.output_dir / f'{prefix}_metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Extracted timestep {metadata["timestep"]}; coordinates in Angstrom')


if __name__ == '__main__':
    main()
