"""Plot final-frame carbon and molybdenum coordinates on shared x-z axes."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[2] / 'data' / 'wrinkles' / 'detection' / 'preprocessed'
prefix = 'wrinkle_130nm_step160000'
fig, ax = plt.subplots(figsize=(13, 5), layout='constrained')
for element, label, color in [('carbon', 'Carbon (C)', '#30343b'),
                              ('molybdenum', 'Molybdenum (Mo)', '#3478bf')]:
    data = np.genfromtxt(folder / f'{prefix}_{element}.csv', delimiter=',', names=True)
    ax.scatter(data['x'], data['z'], s=3, alpha=0.65, linewidths=0,
               color=color, label=label)
ax.set(xlabel='x (Å)', ylabel='z (Å)',
       title='Carbon and molybdenum · final MD frame (step 160,000)\nAll atoms projected onto x–z; vertical scale expanded')
ax.legend(frameon=False, markerscale=3)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(alpha=0.15)
output = folder / f'{prefix}_carbon_mo_xz.png'
fig.savefig(output, dpi=200)
print(output)
