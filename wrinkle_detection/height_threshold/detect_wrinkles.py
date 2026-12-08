"""Wrinkles = regions with carbon-Mo height above 1.2 x the median, extended outwards while the height falls."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FOLDER = Path(__file__).resolve().parents[2] / 'data' / 'wrinkles' / 'detection' / 'preprocessed'
PREFIX = 'wrinkle_130nm_step160000'


def regions(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def detect(delta_z):
    """Return median, seed mask, and tail-extended mask for x-sorted data."""
    median = float(np.median(delta_z))
    seed = delta_z > 1.2 * median
    detected = seed.copy()
    for left, right in regions(seed):
        for endpoint, direction in [(left, -1), (right, 1)]:
            current = endpoint
            while 0 <= current + direction < len(delta_z):
                neighbor = current + direction
                if delta_z[neighbor] > delta_z[current]:
                    break
                detected[neighbor] = True
                if delta_z[neighbor] <= median:
                    break
                current = neighbor
    return median, seed, detected


def main():
    data = np.genfromtxt(FOLDER / f'{PREFIX}_carbon_mo_height_difference.csv',
                         delimiter=',', names=True)
    data = data[np.lexsort((data['carbon_id'], data['carbon_x']))]
    x, dz = data['carbon_x'], data['delta_z']
    median, seed, mask = detect(dz)
    intervals = []
    for left, right in regions(mask):
        intervals.append(dict(x_left=float(x[left]), x_right=float(x[right]),
                              atoms=int(right-left+1),
                              peak_delta_z=float(dz[left:right+1].max())))
    with (FOLDER / f'{PREFIX}_wrinkle_locations.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['carbon_id', 'carbon_x', 'delta_z', 'threshold_seed', 'is_wrinkle'])
        writer.writerows((int(row['carbon_id']), row['carbon_x'], row['delta_z'],
                          int(s), int(w)) for row, s, w in zip(data, seed, mask))
    summary = dict(median=median, threshold=1.2*median, units='angstrom',
                   seed_atoms=int(seed.sum()), wrinkle_atoms=int(mask.sum()),
                   added_tail_atoms=int((mask & ~seed).sum()), regions=intervals)
    (FOLDER / f'{PREFIX}_wrinkle_summary.json').write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(13, 5), layout='constrained')
    ax.scatter(x[~mask], dz[~mask], s=4, color='#777777', alpha=.6, linewidths=0, label='Other atoms')
    ax.scatter(x[mask], dz[mask], s=7, color='#d62728', alpha=.8, linewidths=0, label='Wrinkle (including tails)')
    ax.axhline(median, color='#3478bf', linestyle='--', linewidth=1, label=f'Median = {median:.3f} Å')
    ax.axhline(1.2*median, color='#e39b20', linestyle=':', linewidth=1.2, label=f'1.2 × median = {1.2*median:.3f} Å')
    ax.set(xlabel='Carbon x (Å)', ylabel='Δz = z_C − z_Mo (Å)',
           title='Wrinkle locations from Δz · step 160,000\nMedian threshold with left and right tail extension')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.15)
    fig.savefig(FOLDER / f'{PREFIX}_wrinkles_marked.png', dpi=200)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
