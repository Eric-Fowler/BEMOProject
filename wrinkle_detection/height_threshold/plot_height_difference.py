"""Height of each carbon above the Mo atom nearest in x."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FOLDER = Path(__file__).resolve().parents[2] / 'data' / 'wrinkles' / 'detection' / 'preprocessed'
PREFIX = 'wrinkle_130nm_step160000'


def nearest_mo_x(carbon_x, mo_x, mo_ids):
    """Return original Mo array indices for nearest neighbors on the x axis."""
    order = np.lexsort((mo_ids, mo_x))
    # For identical x coordinates, keep the atom with the smallest ID.
    sorted_x = mo_x[order]
    unique = np.r_[True, sorted_x[1:] != sorted_x[:-1]]
    order = order[unique]
    sorted_x = mo_x[order]
    right = np.searchsorted(sorted_x, carbon_x)
    left = np.clip(right - 1, 0, len(order) - 1)
    right = np.clip(right, 0, len(order) - 1)
    dl = np.abs(carbon_x - sorted_x[left])
    dr = np.abs(carbon_x - sorted_x[right])
    choose_right = (dr < dl) | ((dr == dl) & (mo_ids[order[right]] < mo_ids[order[left]]))
    return order[np.where(choose_right, right, left)]


def main():
    carbon = np.genfromtxt(FOLDER / f'{PREFIX}_carbon.csv', delimiter=',', names=True)
    mo = np.genfromtxt(FOLDER / f'{PREFIX}_molybdenum.csv', delimiter=',', names=True)
    indices = nearest_mo_x(carbon['x'], mo['x'], mo['atom_id'])
    matched = mo[indices]
    dx = np.abs(carbon['x'] - matched['x'])
    dz = carbon['z'] - matched['z']
    # Independently verify every match against a direct search, in bounded chunks.
    for start in range(0, len(carbon), 256):
        stop = min(start + 256, len(carbon))
        distances = np.abs(carbon['x'][start:stop, None] - mo['x'][None, :])
        assert np.allclose(dx[start:stop], distances.min(axis=1), rtol=0, atol=1e-12)
    output = FOLDER / f'{PREFIX}_carbon_mo_height_difference.csv'
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['carbon_id', 'carbon_x', 'carbon_z', 'mo_id', 'mo_x', 'mo_z', 'abs_dx', 'delta_z'])
        for c, m, distance, difference in zip(carbon, matched, dx, dz):
            writer.writerow([int(c['atom_id']), c['x'], c['z'], int(m['atom_id']), m['x'], m['z'], distance, difference])
    fig, ax = plt.subplots(figsize=(13, 5), layout='constrained')
    ax.scatter(carbon['x'], dz, s=4, alpha=0.65, linewidths=0, color='#7546a3')
    ax.set(xlabel='Carbon x (Å)', ylabel='Δz = z_C − z_Mo (Å)',
           title='Carbon–Mo height difference · final frame (step 160,000)\nEach carbon matched to nearest Mo in x only')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.15)
    fig.savefig(FOLDER / f'{PREFIX}_carbon_mo_height_difference.png', dpi=200)
    print(f'Verified {len(indices)} matches against direct nearest-neighbor search.')
    print(f'Delta z range: {dz.min():.6f} to {dz.max():.6f} Angstrom')
    print(f'Maximum x separation: {dx.max():.6f} Angstrom')
    print(f'Saved {output.name} and corresponding PNG')


if __name__ == '__main__':
    main()
