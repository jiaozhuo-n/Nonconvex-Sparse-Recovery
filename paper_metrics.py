"""Recompute the seven reported metrics from the original saved model predictions."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import quality_metrics as quality
from image_utils import image_metrics

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs/image_metrics"

ADDED_2018 = {
    'istanetplus': 'ISTA-Net+',
    'ampnet': 'AMP-Net',
    'qista': 'QISTA-ImageNet',
    'tista': 'TISTA',
    'alista': 'ALISTA',
    'hyperlista': 'HyperLISTA',
}
ADDED_NEW = {
    'rkccsnet': 'RK-CCSNet',
    'ffdnet': 'FFDNet',
    'scsnet': 'SCSNet',
    'admmcsnet': 'ADMM-CSNet',
    'mrccsnet': 'MR-CCSNet',
    'casnet': 'CASNet',
    'lapran': 'LAPRAN',
    'dpanet': 'DPA-Net',
    'drunet': 'DRUNet',
}
ORIGINAL = {
    'nestd': 'NesTD-Net',
    'usbnet': 'USB-Net',
    'csformer': 'CSformer',
    'damp': 'D-AMP',
}
SPECIAL = {'cppnet': 'CPP-Net', 'hunet': 'HUNet'}
METHODS = {'alepom': 'ALePOM', 'proposed': 'Proposed', **ORIGINAL,
           **ADDED_2018, **ADDED_NEW, **SPECIAL}
ADDED_17 = {**ADDED_2018, **ADDED_NEW, **SPECIAL}
METRICS = ('psnr', 'ssim', 'fsim', 'gmsd', 'mse', 'mae', 'lepr_percent')
CONDITION = ('probability', 0.02, 0.5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def locate_restoration(method, image_id):
    return HERE / "assets/reconstructions" / image_id / f"{method}_raw.npy"


def compute() -> tuple[list[dict], list[dict], dict]:
    manifest = json.loads((HERE / 'data/test_manifest.json').read_text(encoding='utf-8-sig'))
    photos = manifest['images']
    image_ids = {p['id'] for p in photos}
    if len(image_ids) != 24:
        raise ValueError('Expected Kodak24')
    per_image = []
    input_hashes = {}
    for photo in photos:
        target_path = HERE / photo['path']
        if sha256(target_path) != photo['sha256']:
            raise ValueError(f'Test photograph hash mismatch: {photo["id"]}')
        target = np.asarray(Image.open(target_path).convert('L'), dtype=np.float32) / 255.0
        if target.shape != (photo['height'], photo['width']):
            raise ValueError(f'Unexpected image shape: {photo["id"]}')
        reference_fsim = quality.fsim_features(target)
        reference_gmsd = quality.gmsd_features(target)
        input_hashes[photo['id']] = photo['sha256']
        for method in METHODS:
            path = locate_restoration(method, photo['id'])
            raw = np.load(path, allow_pickle=False)
            if raw.shape != target.shape or not np.isfinite(raw).all():
                raise ValueError(f'Invalid saved restoration: {path}')
            raw = raw.astype(np.float32, copy=False)
            clipped = np.clip(raw, 0.0, 1.0)
            basic = image_metrics(raw, target)
            delta = clipped.astype(np.float64) - target.astype(np.float64)
            row = dict(image=photo['id'], method=method, label=METHODS[method],
                       seed=2025, probability=CONDITION[1], amplitude=CONDITION[2],
                       psnr=basic['psnr'],
                       ssim=basic['ssim'],
                       fsim=quality.fsim(reference_fsim, quality.fsim_features(clipped)),
                       gmsd=quality.gmsd(reference_gmsd, quality.gmsd_features(clipped)),
                       mse=basic['mse'], mae=float(np.abs(delta).mean()),
                       lepr_percent=float((np.abs(delta) > .05).mean() * 100.0),
                       restoration_sha256=sha256(path), target_sha256=photo['sha256'])
            if not all(math.isfinite(row[k]) for k in METRICS):
                raise ValueError(f'Nonfinite metric: {method}/{photo["id"]}')
            per_image.append(row)
        print(f'COMPUTED {photo["id"]} / {len(METHODS)} methods', flush=True)

    # Compare independently recomputed PSNR/SSIM against each run's primary
    # per-image metrics. This catches any mismatched output path or condition.
    source_rows = {
        (row['method'], row['image']): row
        for row in read_csv(HERE / 'reference/primary_psnr_ssim.csv')
    }
    checks = []
    for row in per_image:
        key = (row['method'], row['image'])
        if key not in source_rows:
            raise ValueError(f'Missing source metric for {key}')
        old = source_rows[key]
        for metric in ('psnr', 'ssim'):
            difference = abs(float(old[metric]) - row[metric])
            if difference > 3e-4:
                raise ValueError(f'{metric} mismatch for {key}: {old[metric]} vs {row[metric]}')
        checks.append(dict(method=row['method'], image=row['image'],
                           psnr_difference=abs(float(old['psnr']) - row['psnr']),
                           ssim_difference=abs(float(old['ssim']) - row['ssim'])))

    summary = []
    for method, label in METHODS.items():
        own = [r for r in per_image if r['method'] == method]
        item = dict(method=method, label=label, image_count=len(own), training_seeds=1)
        for metric in METRICS:
            values = np.asarray([r[metric] for r in own], dtype=np.float64)
            item[metric + '_mean'] = float(values.mean())
            item[metric + '_image_sd'] = float(values.std(ddof=1))
        summary.append(item)
    summary.sort(key=lambda r: r['psnr_mean'], reverse=True)
    return per_image, summary, dict(input_hashes=input_hashes, checks=checks)


def write_added_table(summary: list[dict]) -> None:
    rows = [r for r in summary if r['method'] in ADDED_17]
    fields = ['method', 'label', 'image_count', 'training_seeds']
    fields += [key for metric in METRICS for key in (metric + '_mean', metric + '_image_sd')]
    write_csv(OUT / 'metrics_17_added_models.csv', [{k: r[k] for k in fields} for r in rows])
    lines = [
        '# 新增 17 个外部模型的主条件指标', '',
        'Seed 2025；Kodak24；异常概率 p=0.02；异常幅度标准差 0.5。数值为 24 张图像的均值 ± 样本标准差（不是多随机种子标准差）。PSNR、SSIM、FSIM、GMSD、MSE、MAE 和 LEPR 均基于统一的 [0,1] 裁剪后恢复图像计算；LEPR 阈值为绝对像素误差 > 0.05。', '',
        '| Method | PSNR (dB) | SSIM | FSIM | GMSD | MSE (×10⁻⁴) | MAE (×10⁻³) | LEPR (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        values = [
            f'{r["psnr_mean"]:.4f} ± {r["psnr_image_sd"]:.4f}',
            f'{r["ssim_mean"]:.4f} ± {r["ssim_image_sd"]:.4f}',
            f'{r["fsim_mean"]:.4f} ± {r["fsim_image_sd"]:.4f}',
            f'{r["gmsd_mean"]:.4f} ± {r["gmsd_image_sd"]:.4f}',
            f'{r["mse_mean"] * 1e4:.4f} ± {r["mse_image_sd"] * 1e4:.4f}',
            f'{r["mae_mean"] * 1e3:.4f} ± {r["mae_image_sd"] * 1e3:.4f}',
            f'{r["lepr_percent_mean"]:.4f} ± {r["lepr_percent_image_sd"]:.4f}',
        ]
        lines.append('| ' + r['label'] + ' | ' + ' | '.join(values) + ' |')
    (OUT / 'metrics_17_added_models.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_image, summary, provenance = compute()
    write_csv(OUT / 'per_image_metrics_23_methods.csv', per_image)
    write_csv(OUT / 'summary_23_methods.csv', summary)
    write_added_table(summary)
    provenance.update(dict(
        methods={k: v for k, v in METHODS.items()}, added_methods=list(ADDED_17),
        original_four=list(ORIGINAL), primary_condition=dict(family=CONDITION[0], probability=CONDITION[1], amplitude_sd=CONDITION[2]),
        image_count=24, training_seeds=[2025], metric_implementation=str(QUALITY_FILE),
        metric_implementation_sha256=sha256(QUALITY_FILE),
        clipping=[0, 1], lepr_threshold=.05,
        axis_ranges='per-plot observed min/max padded by 6 percent',
        scatter_pairs=[f'{x}_vs_{y}' for x, y in (('ssim','psnr'),('fsim','psnr'),('gmsd','psnr'),('mse','psnr'),('mae','psnr'),('lepr_percent','psnr'),('ssim','fsim'),('mae','mse'))],
    ))
    (OUT / 'provenance_and_checks.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(methods=len(METHODS), added=len(ADDED_17), per_image_rows=len(per_image),
                          psnr_ssim_checks=len(provenance['checks']), outputs=str(OUT)), ensure_ascii=False))
