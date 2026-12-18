"""Natural-photo restoration by compressed recovery of sparse sensor outliers.

Observation z = x + e + w; e is a sparse additive sensor corruption. A fixed
high-frequency orthoprojector gives b = H z = H e + H x + H w. ALePOM,
Proposed and full TIP architectures estimate e from the same b; restoration
uses z - e_hat. All photo coefficients and all evaluated pixels are retained.
This is a corruption-recovery adaptation of the external CS architectures,
not a claim to reproduce their original image-CS benchmark protocols.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import common as run

VERSION = "natural-impulse-error-recovery-v1"


def corrupt(x, options, seed, fixed_probability=None):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    block, batch, _, height, width = options.block, *x.shape
    gh, gw = height // block, width // block
    if fixed_probability is None:
        probability = .005 + .035 * torch.rand(batch, 1, gh, gw, generator=generator)
        amplitude = .3 + .4 * torch.rand(batch, 1, gh, gw, generator=generator)
    else:
        probability = torch.full((batch, 1, gh, gw), fixed_probability)
        amplitude = torch.full_like(probability, .5)
    probability = probability.repeat_interleave(block, 2).repeat_interleave(block, 3)
    amplitude = amplitude.repeat_interleave(block, 2).repeat_interleave(block, 3)
    mask = torch.rand(x.shape, generator=generator) < probability
    error = mask * torch.randn(x.shape, generator=generator) * amplitude
    dense = torch.randn(x.shape, generator=generator) * (.1 / 255.)
    return x + error + dense, error


def sensor_for(options, folder, device, scale):
    target = folder / "sensor.pt"
    if target.exists():
        return {k: v.to(device) if torch.is_tensor(v) else v
                for k, v in torch.load(target, map_location="cpu", weights_only=True).items()}
    block, n = options.block, options.block ** 2
    basis = run.images.dct_basis(block)
    frequencies = [(i * i + j * j, i, j) for i in range(block) for j in range(block)]
    ordered = [i * block + j for _, i, j in sorted(frequencies)]
    # Remove the 4x4 lowest radial-frequency count, not clean photo statistics.
    allowed = np.asarray(ordered[16:])
    rng = np.random.default_rng(options.seed)
    selected = rng.choice(allowed, round(n * options.rate), replace=False)
    H = torch.as_tensor(basis[selected].copy(), device=device)
    B = H.T / H.square().sum(0).clamp_min(1e-8)[:, None]
    sensor = dict(phi=H, A=H, B=B, basis=torch.eye(n, device=device),
                  scale=scale, block=block, measurements=len(H), seed=options.seed,
                  dct_frequency_indices=selected.tolist())
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in sensor.items()}, target)
    return sensor


def measure(z, sensor):
    block = sensor["block"]
    return F.conv2d(z.to(sensor["phi"].device), sensor["phi"].reshape(-1, 1, block, block),
                    stride=block) / sensor["scale"]


class SparseErrorModel(nn.Module):
    def __init__(self, method, sensor, options, trial):
        super().__init__()
        self.block = sensor["block"]
        spectral = float(torch.linalg.matrix_norm(sensor["B"] @ sensor["A"], ord=2))
        settings = dict(trial, gamma=trial["step_factor"] / spectral)
        args = run.model_args(options, sensor["A"].shape[1], len(sensor["A"]), settings)
        self.network = run.ext.make_model(method, sensor["A"], sensor["B"], args)
        with torch.no_grad():
            thresholds = torch.logspace(math.log10(trial["theta"] * 3),
                                       math.log10(trial["theta"] * .25), options.layers,
                                       device=sensor["phi"].device)
            self.network.raw_theta.copy_(torch.log(torch.expm1(thresholds)))

    def forward(self, y):
        batch, measurements, height, width = y.shape
        rows = y.permute(0, 2, 3, 1).reshape(-1, measurements)
        error = self.network(rows).reshape(batch, height * width, self.block ** 2).transpose(1, 2)
        return F.fold(error, (height * self.block, width * self.block), self.block, stride=self.block)


def make_model(method, sensor, options, trial):
    if method in ("proposed", "alepom"):
        return SparseErrorModel(method, sensor, options, trial).to(sensor["phi"].device)
    return run.make_external(method, sensor["phi"], options.block)


@torch.no_grad()
def evaluate(model, photos, sensor, options, probability=.02, method=None):
    model.eval()
    rows = []
    block = options.block
    for photo in photos:
        truth = run.gray(photo["path"])
        height, width = truth.shape
        padded = np.pad(truth, ((0, -height % block), (0, -width % block)), mode="reflect")
        x = torch.from_numpy(padded.copy())[None, None]
        noise_seed = options.seed + int(run.hashlib.sha256(photo["id"].encode()).hexdigest()[:7], 16)
        z, error = corrupt(x, options, noise_seed, probability)
        predicted_error = model(measure(z, sensor)).squeeze().cpu().numpy() * sensor["scale"]
        restored = z.squeeze().numpy() - predicted_error
        row = dict(image=photo["id"], seed=options.seed, method=method, probability=probability,
                   **run.images.image_metrics(restored[:height, :width], truth))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=run.HERE / "impulse_screen_b16_k8")
    parser.add_argument("--methods", default=",".join(run.METHODS))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--crop", type=int, default=32)
    parser.add_argument("--rate", type=float, default=.5)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--min-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    options.output.mkdir(parents=True, exist_ok=True)
    manifest = run.development(options)
    tx = run.crops(manifest["train_selected"], options.n_train, options.crop, 99101)
    vx = run.crops(manifest["validation_selected"], options.n_val, options.crop, 99102)
    tz, te = corrupt(tx, options, options.seed + 81000)
    vz, ve = corrupt(vx, options, options.seed + 82000)
    scale = float(te.square().mean().sqrt())
    protocol = dict(version=VERSION, settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(options).items() if k != "methods"},
                    photo_manifest=manifest, input="Only shared H z / training-global outlier RMS",
                    target="Sparse sensor error / training-global outlier RMS; common pixel MSE",
                    corruption="Independent Bernoulli-Gaussian outliers: probability .005-.04, standard deviation .3-.7 per block; dense AWGN .1/255",
                    primary_probability=.02, primary_outlier_std=.5, pixel_clipping="Final restorations only, identically for every method",
                    inference_uses_clean_image=False, inference_uses_true_mask=False,
                    source_hashes={p.name: run.sha(p) for p in [Path(__file__), run.HERE / "common.py", run.HERE / "official_adapters.py"]},
                    model_scope="Full TIP CS architectures adapted to sparse-corruption recovery; fixed shared H; original native depths retained")
    path = options.output / "protocol.json"
    if path.exists() and run.read(path) != protocol:
        raise ValueError("Protocol changed; choose a new output folder")
    run.save(path, protocol)
    sensor = sensor_for(options, options.output, device, scale)
    if not options.methods:
        return
    ty, vy = measure(tz, sensor), measure(vz, sensor)
    te, ve = te.to(device) / scale, ve.to(device) / scale
    records, results = [], []
    for method in [method for method in options.methods.split(",") if method]:
        trials = ([dict(theta=.08, q=.2, step_factor=.99, lr=.003),
                   dict(theta=.25, q=.5, step_factor=1.5, lr=.003)]
                  if method in ("proposed", "alepom") else [dict(lr=.0001), dict(lr=.001)])
        best_path, best_error = None, float("inf")
        for index, trial in enumerate(trials[:options.trials]):
            run.core.set_seed(options.seed)
            model = make_model(method, sensor, options, trial)
            target = options.output / f"{method}_trial{index}.pt"
            saved = run.train_one(model, method, te, ty, ve, vy, options, trial, target)
            row = dict(method=method, trial=index, validation_mse=saved["validation_mse"],
                       best_epoch=saved["best_epoch"], epochs_completed=saved["epochs_completed"],
                       parameter_count=saved["parameter_count"], seconds=saved["seconds"], checkpoint=str(target))
            records.append(row)
            run.csvsave(options.output / "all_trials.csv", records)
            if saved["validation_mse"] < best_error:
                best_path, best_error = target, saved["validation_mse"]
            del model, saved
            torch.cuda.empty_cache()
        saved = torch.load(best_path, map_location="cpu", weights_only=True)
        model = make_model(method, sensor, options, saved["trial"])
        model.load_state_dict(saved["state"])
        own = evaluate(model, manifest["validation_selected"], sensor, options, method=method)
        results.extend(own)
        run.csvsave(options.output / "validation_photos.csv", results)
        summary = dict(method=method, checkpoint=str(best_path), checkpoint_sha256=run.sha(best_path),
                       **{k: float(np.mean([r[k] for r in own])) for k in ("psnr", "ssim", "mse", "raw_psnr", "raw_mse")})
        run.save(options.output / f"{method}_selection.json", summary)
        print("VALIDATION", json.dumps(summary), flush=True)
        del model
        torch.cuda.empty_cache()
    run.csvsave(options.output / "validation_summary.csv", [run.read(p) for p in options.output.glob("*_selection.json")])
    print("FINISHED", str(options.output), flush=True)


if __name__ == "__main__":
    main()
