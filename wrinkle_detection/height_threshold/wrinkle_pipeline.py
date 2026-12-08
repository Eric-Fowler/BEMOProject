"""The height-threshold detection on every frame -> labels CSV + video.

    python wrinkle_detection/height_threshold/wrinkle_pipeline.py
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import imageio_ffmpeg
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `from <stage> import ...`
from wrinkle_detection.height_threshold.plot_height_difference import nearest_mo_x
from wrinkle_detection.height_threshold.detect_wrinkles import detect

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]          # repo root


def read_frames(path):
    """Stream complete frames as columns id,type,x,y,z, in original units (Å)."""
    with Path(path).open() as f:
        while True:
            header = f.readline()
            if not header:
                return
            if header.strip() != 'ITEM: TIMESTEP':
                raise ValueError('Expected timestep header')
            step = int(f.readline())
            if f.readline().strip() != 'ITEM: NUMBER OF ATOMS':
                raise ValueError('Expected atom count header')
            n = int(f.readline())
            if not f.readline().startswith('ITEM: BOX BOUNDS'):
                raise ValueError('Expected box bounds')
            bounds = np.array([list(map(float, f.readline().split())) for _ in range(3)])
            if bounds.shape != (3, 2):
                raise ValueError('Only orthogonal boxes are supported')
            header = f.readline().split()
            if header[:2] != ['ITEM:', 'ATOMS']:
                raise ValueError('Expected atom columns')
            cols = header[2:]
            indices = [cols.index(name) for name in ['id', 'type', 'x', 'y', 'z']]
            rows = []
            for _ in range(n):
                row = f.readline().split()
                if len(row) != len(cols):
                    raise ValueError(f'Incomplete frame at step {step}')
                rows.append([float(row[i]) for i in indices])
            data = np.asarray(rows)
            if not np.isfinite(data).all() or len(np.unique(data[:, 0])) != n:
                raise ValueError('Invalid coordinates or duplicate atom IDs')
            yield step, bounds, data


def locate_wrinkles(carbon_xz, mo_xz, carbon_ids=None, mo_ids=None):
    """Return matches, delta_z, median, seeds and labels in carbon input order.

    Inputs are N×2 and M×2 arrays of (x,z). Matching permits Mo reuse;
    ties choose the smallest Mo ID. Tails use carbon x order, then carbon ID.
    """
    c, m = np.asarray(carbon_xz), np.asarray(mo_xz)
    if c.ndim != 2 or m.ndim != 2 or c.shape[1] != 2 or m.shape[1] != 2 or not len(c) or not len(m):
        raise ValueError('Expected nonempty (x,z) arrays of shape (N,2)')
    if not np.isfinite(c).all() or not np.isfinite(m).all():
        raise ValueError('Coordinates must be finite')
    carbon_ids = np.arange(len(c)) if carbon_ids is None else np.asarray(carbon_ids)
    mo_ids = np.arange(len(m)) if mo_ids is None else np.asarray(mo_ids)
    matched = nearest_mo_x(c[:, 0], m[:, 0], mo_ids)
    dz = c[:, 1] - m[matched, 1]
    order = np.lexsort((carbon_ids, c[:, 0]))
    median, sorted_seed, sorted_mask = detect(dz[order])
    seed, mask = np.empty(len(c), dtype=bool), np.empty(len(c), dtype=bool)
    seed[order], mask[order] = sorted_seed, sorted_mask
    return matched, dz, median, seed, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data' / 'md' / 'wrinkle_130nm.lammpstrj')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'wrinkles' / 'detection' / 'videos')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--timestep-ps', type=float, default=.001)
    args = parser.parse_args()
    if args.fps <= 0 or args.timestep_ps <= 0:
        parser.error('fps and timestep-ps must be positive')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.input.stem
    count, low, high = 0, float('inf'), -float('inf')
    print('Scanning trajectory for fixed plot limits...', flush=True)
    for step, bounds, data in read_frames(args.input):
        low, high = min(low, data[:, 4].min()), max(high, data[:, 4].max())
        count += 1
    if not count:
        raise ValueError('Empty trajectory')
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    fig.subplots_adjust(left=.08, right=.79, bottom=.09, top=.86, hspace=.48)
    artists = {}
    for key, color, label, size in [('mo', '#3478bf', 'Molybdenum', 2),
                                   ('carbon', '#555555', 'Other carbon', 3),
                                   ('wrinkle', '#e02020', 'Wrinkle carbon', 5)]:
        artists[key] = [ax.scatter([], [], s=size, c=color, linewidths=0, alpha=.8, label=label)
                        for ax in axes]
    axes[0].set(xlim=bounds[0]/10, ylim=bounds[1]/10, xlabel='x (nm)', ylabel='y (nm)',
                title='Top view · carbon wrinkle labels')
    axes[1].set(xlim=bounds[0]/10, ylim=(low/10-.05, high/10+.05), xlabel='x (nm)', ylabel='z (nm)',
                title='Carbon and Mo side view · vertical scale expanded')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, markerscale=3)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    title = fig.suptitle('', fontsize=13)
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=args.fps, codec='libx264', bitrate=3500,
                         extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
    video = out / f'{prefix}_wrinkles.mp4'
    with (out / f'{prefix}_frame_summary.csv').open('w', newline='') as f, writer.saving(fig, str(video), dpi=100):
        summary = csv.writer(f)
        summary.writerow(['step', 'time_ps', 'median_A', 'threshold_A', 'seed_atoms', 'wrinkle_atoms'])
        for i, (step, bounds, data) in enumerate(read_frames(args.input)):
            carbon, mo = data[data[:, 1] == 1], data[data[:, 1] == 2]
            matched, dz, median, seed, mask = locate_wrinkles(carbon[:, [2, 4]], mo[:, [2, 4]], carbon[:, 0], mo[:, 0])
            for key, points in [('mo', mo), ('carbon', carbon[~mask]), ('wrinkle', carbon[mask])]:
                artists[key][0].set_offsets(points[:, [2, 3]]/10 if key != 'mo' else np.empty((0, 2)))
                artists[key][1].set_offsets(points[:, [2, 4]]/10)
            title.set_text(f'{prefix} · {step*args.timestep_ps:g} ps · step {step:,}\n'
                           f'Wrinkle carbon: {mask.sum():,} / {len(carbon):,} · threshold: {1.2*median:.3f} Å')
            summary.writerow([step, step*args.timestep_ps, median, 1.2*median, seed.sum(), mask.sum()])
            writer.grab_frame()
            if i == 0:
                fig.savefig(out / f'{prefix}_wrinkles_first.png', dpi=100)
            if i % 100 == 0:
                print(f'Rendered {i+1}/{count} frames', flush=True)
        fig.savefig(out / f'{prefix}_wrinkles_last.png', dpi=150)
    with (out / f'{prefix}_final_labels.csv').open('w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['carbon_id', 'x', 'y', 'z', 'mo_id', 'delta_z', 'threshold_seed', 'is_wrinkle'])
        table.writerows([int(c[0]), *c[2:5], int(mo[j, 0]), d, int(s), int(w)]
                       for c, j, d, s, w in zip(carbon, matched, dz, seed, mask))
    reader = imageio_ffmpeg.read_frames(str(video), pix_fmt='rgb24')
    next(reader)
    decoded = sum(1 for _ in reader)
    if decoded != count:
        raise ValueError(f'Video frame mismatch: {decoded} vs {count}')
    (out / f'{prefix}_manifest.json').write_text(json.dumps(dict(
        source=str(args.input), frames=count, decoded_frames=decoded,
        fps=args.fps, duration_seconds=count/args.fps, final_step=step,
        timestep_ps=args.timestep_ps, final_wrinkle_atoms=int(mask.sum()),
        method='Nearest x, per-frame 1.2 * median threshold, monotone tail extension; no smoothing or wrapping'), indent=2))
    print(f'Verified {decoded} frames. Saved {video}', flush=True)


if __name__ == '__main__':
    main()
