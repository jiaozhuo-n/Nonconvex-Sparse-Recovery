"""Draw the paper’s natural-image scatter plots and visual comparison."""
from __future__ import annotations

import csv
import json
import hashlib
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "reference/summary.csv"
OUT = HERE.parent / "runs/image_figures"
PAIRS = [('ssim', 'psnr'), ('mae', 'psnr'), ('ssim', 'fsim')]

def padded_range(values):
    low, high = min(values), max(values)
    span = high - low or max(abs(low), 1.0) * .1
    return low - .06 * span, high + .06 * span

def scatter():
    with SUMMARY.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 23 or len({r['method'] for r in rows}) != 23:
        raise ValueError('Expected exactly 23 distinct methods in saved results.')
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 12,
                         'legend.fontsize': 8, 'pdf.fonttype': 42})
    labels = {'psnr': 'PSNR (dB)', 'ssim': 'SSIM', 'fsim': 'FSIM',
              'mae': 'MAE (×10⁻³)'}
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h', 'H', 'p', '*', '8', 'd']
    palette = plt.get_cmap('tab20')
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for xm, ym in PAIRS:
        fig, ax = plt.subplots(figsize=(10, 8))
        xs = [float(r[xm + '_mean']) * (1e3 if xm == 'mae' else 1.0) for r in rows]
        ys = [float(r[ym + '_mean']) for r in rows]
        sizes = []
        for i, (r, x, y) in enumerate(zip(rows, xs, ys)):
            method = r['method']
            color = '#d62728' if method == 'proposed' else '#1f77b4' if method == 'alepom' else palette(i % 20)
            marker = '*' if method == 'proposed' else 'o' if method == 'alepom' else markers[(i - 2) % len(markers)]
            size = 150 if method == 'proposed' else 90 if method == 'alepom' else 66
            sizes.append(size)
            ax.scatter(x, y, label=r['label'], s=size, marker=marker, color=color,
                       edgecolors='black', linewidths=.35, alpha=.95, zorder=4 if method == 'proposed' else 3)
        ax.set_xlim(*padded_range(xs))
        ax.set_ylim(*padded_range(ys))
        ax.set_xlabel(labels[xm])
        ax.set_ylabel(labels[ym])
        ax.grid(True, alpha=.28, linewidth=.7)
        ax.margins(0)
        corner = 'upper right' if xm == 'mae' else 'upper left'
        legend = ax.legend(ncol=2, loc=corner, fontsize=10, markerscale=1.15, frameon=True,
                           framealpha=.95, columnspacing=1.0, handletextpad=.45,
                           labelspacing=.55, borderpad=.6)
        fig.subplots_adjust(left=.12, right=.98, top=.97, bottom=.12)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = legend.get_window_extent(renderer)
        overlaps = []
        for r, x, y, size in zip(rows, xs, ys, sizes):
            px, py = ax.transData.transform((x, y))
            radius = size ** .5 * fig.dpi / 72 / 2 + 3
            if bounds.overlaps(Bbox.from_extents(px-radius, py-radius, px+radius, py+radius)):
                overlaps.append(r['label'])
        if overlaps:
            raise RuntimeError(f'{xm}_vs_{ym}: legend overlaps {overlaps}')
        if not ax.bbox.contains(bounds.x0, bounds.y0) or not ax.bbox.contains(bounds.x1, bounds.y1):
            raise RuntimeError('Legend is not fully inside the axes.')
        stem = xm + '_vs_' + ym
        fig.savefig(OUT / (stem + '.png'), dpi=240, bbox_inches='tight')
        fig.savefig(OUT / (stem + '.pdf'), bbox_inches='tight')
        plt.close(fig)
        reports.append({'figure': stem, 'legend': corner, 'methods': len(rows),
                        'point_overlaps': overlaps, 'xlim': padded_range(xs), 'ylim': padded_range(ys)})
    print(json.dumps({'output': str(OUT), 'figures': reports}, ensure_ascii=False, indent=2))

OUTPUT_STEM = 'restoration_montage_9cols'

# These are five recent external models already included in the 23-method
# evaluation.  DPUNet is intentionally excluded because it is not part of the
# paper's selected comparison set.
METHODS = (
    ('proposed', 'Proposed', 'base'),
    ('alepom', 'ALePOM', 'base'),
    ('hunet', 'HUNet', 'hunet'),
    ('usbnet', 'USB-Net', 'base'),
    ('cppnet', 'CPP-Net', 'cppnet'),
    ('nestd', 'NesTD-Net', 'base'),
    ('csformer', 'CSformer', 'base'),
)
PUBLICATION_YEARS = {
    'HUNet': 'CVPR 2025',
    'USB-Net': 'IEEE TIP 2025',
    'CPP-Net': 'CVPR 2024',
    'NesTD-Net': 'IEEE TIP 2024',
    'CSformer': 'IEEE TIP 2023',
}



def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restoration(method, image_id):
    return HERE / "assets/reconstructions" / image_id / f"{method}_raw.npy"

def montage() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open(encoding='utf-8-sig', newline='') as handle:
        comparison_methods = {r['method'] for r in csv.DictReader(handle)}
    if len(comparison_methods) != 23:
        raise ValueError('Expected the current 23-method comparison table.')
    outside = {method for method, _, _ in METHODS} - comparison_methods
    if outside:
        raise ValueError(f'Montage methods absent from the comparison table: {sorted(outside)}')
    manifest = json.loads((HERE / 'data/test_manifest.json').read_text(encoding='utf-8-sig'))
    photos = [p for p in manifest['images'] if p.get('low_texture')][:4]
    if len(photos) != 4:
        raise ValueError(f'Expected four low-texture Kodak photographs, found {len(photos)}')
    columns = [('original', 'Original', None), ('noisy', 'Observed', 'base')]
    columns += [(key, label, source) for key, label, source in METHODS]
    if len(columns) != 9:
        raise ValueError(f'Expected nine columns, found {len(columns)}')

    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 14, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(4, 9, figsize=(19.2, 7.2), squeeze=False)
    records = []
    metric_labels = []
    for row, photo in enumerate(photos):
        image_id = photo['id']
        target_path = HERE / photo['path']
        if digest(target_path) != photo['sha256']:
            raise ValueError(f'Photograph hash mismatch: {image_id}')
        target = np.asarray(Image.open(target_path).convert('L'), dtype=np.float32) / 255.0
        for col, (method, title, _source) in enumerate(columns):
            if method == 'original':
                output = target
            else:
                path = restoration(method, image_id)
                output_raw = np.load(path, allow_pickle=False)
                if output_raw.shape != target.shape or not np.isfinite(output_raw).all():
                    raise ValueError(f'Invalid restoration: {path}')
                output = np.clip(output_raw, 0.0, 1.0)
                records.append(dict(image=image_id, method=method, label=title,
                                    restoration=str(path), restoration_sha256=digest(path)))
            ax = axes[row, col]
            ax.imshow(output, cmap='gray', vmin=0, vmax=1)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title, fontsize=13, pad=5)
            if method != 'original':
                mse = float(np.mean((output.astype(np.float64) - target.astype(np.float64)) ** 2))
                psnr = -10.0 * math.log10(max(mse, 1e-20))
                ssim = structural_similarity(target, output, data_range=1.0,
                                             gaussian_weights=True, sigma=1.5,
                                             use_sample_covariance=False)
                label = ax.text(.5, -.035, f'{psnr:.2f} dB / {ssim:.4f}',
                                ha='center', va='top', transform=ax.transAxes, fontsize=13)
                metric_labels.append((row, col, label))
    fig.subplots_adjust(left=.008, right=.992, top=.94, bottom=.055,
                        wspace=.055, hspace=.10)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row, col, label in metric_labels:
        bounds = label.get_window_extent(renderer)
        if row < len(photos) - 1 and bounds.overlaps(axes[row + 1, col].get_window_extent(renderer)):
            raise ValueError(f'Metric label overlaps the next image row: row={row}, col={col}')
        if col < len(columns) - 1:
            neighbor = next((other for r, c, other in metric_labels if r == row and c == col + 1), None)
            if neighbor is not None and bounds.overlaps(neighbor.get_window_extent(renderer)):
                raise ValueError(f'Adjacent metric labels overlap: row={row}, col={col}')
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{OUTPUT_STEM}.{extension}",
                    dpi=230 if extension == "png" else None)
    plt.close(fig)
    metadata = dict(
        status='complete', columns=[x[1] for x in columns],
        added_external_models=[x[1] for x in METHODS if x[0] not in ('proposed', 'alepom')],
        publication_years=PUBLICATION_YEARS,
        selected_images=[dict(id=p['id'], sha256=p['sha256']) for p in photos],
        condition=dict(seed=2025, probability=.02, amplitude_sd=.5),
        metric='per-image PSNR and SSIM after common clipping to [0,1]',
        records=records,
        comparison_method_count=len(comparison_methods),
        all_displayed_methods_in_comparison=True,
        layout=dict(figure_inches=[19.2, 7.2], metric_fontsize=13,
                    title_fontsize=13, wspace=.055, hspace=.10,
                    metric_label_overlap_check='passed'),
    )
    (OUT / f'{OUTPUT_STEM}.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Saved {OUT / (OUTPUT_STEM + '.pdf')}")
