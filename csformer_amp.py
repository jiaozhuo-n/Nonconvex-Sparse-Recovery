"""Train CSformer and tune a Bernoulli-Gaussian MMSE D-AMP baseline."""
from __future__ import annotations

import argparse
import collections.abc
import csv
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sparse_corruption as experiment
from observations import conditions as condition_list, observation

run = experiment.run
HERE = Path(__file__).resolve().parent
CS_ROOT = HERE / "vendor" / "CSformer"
if "torch._six" not in sys.modules:
    shim = types.ModuleType("torch._six")
    shim.container_abcs = collections.abc
    sys.modules["torch._six"] = shim
def csformer_class():
    if str(CS_ROOT) not in sys.path:
        sys.path.insert(0, str(CS_ROOT))
    from models.CSformer import CSformer
    return CSformer


def cs_args(measurements):
    return SimpleNamespace(n_input=measurements, bottom_width=8, gf_dim=128, img_size=64,
                           g_depth="5,5,5,5", g_window_size=8, num_heads="16,8,4,2",
                           cnnnorm_type="BatchNorm", g_norm="ln", g_mlp=4, g_act="gelu",
                           datarange="-11")


class CSformerError(nn.Module):
    def __init__(self, sensor):
        super().__init__()
        self.net = csformer_class()(cs_args(sensor["phi"].shape[0]))
        with torch.no_grad():
            self.net.Phi.copy_(sensor["phi"].detach().cpu())
            self.net.PhiT.copy_(sensor["phi"].detach().cpu().T)
        # The upstream CS image head ends in tanh, which cannot represent
        # sparse error values after normalization by the small shared scale.
        # Keep the full CSformer body and use a linear error-prediction head.
        self.net.td.to_rgb[-1] = nn.Identity()
        # CSformer's sensing and backprojection matrices represent the shared
        # physical operator here; only its reconstruction network is trainable.
        self.net.Phi.requires_grad_(False)
        self.net.PhiT.requires_grad_(False)

    def forward(self, noisy):
        return self.net(noisy)[0]


def train_csformer(source_folder, output):
    protocol = run.read(source_folder / "protocol.json")
    settings = SimpleNamespace(**protocol["settings"])
    sensor = torch.load(source_folder / "sensor.pt", map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    sensor_device = {k: v.to(device) if torch.is_tensor(v) else v for k, v in sensor.items()}
    manifest = run.development(settings)
    train_x = run.crops(manifest["train_selected"], 256, 64, 99101)
    val_x = run.crops(manifest["validation_selected"], 64, 64, 99102)
    train_z, train_e = experiment.corrupt(train_x, settings, settings.seed + 81000)
    val_z, val_e = experiment.corrupt(val_x, settings, settings.seed + 82000)
    scale = float(sensor["scale"])
    tx, ty = train_z.to(device), (train_e / scale).to(device)
    vx, vy = val_z.to(device), (val_e / scale).to(device)
    output.mkdir(parents=True, exist_ok=True)
    run.save(output / "csformer_protocol.json", dict(
        method="CSformer TIP 2023, full upstream architecture with task-appropriate linear output head", source_manifest=run.read(CS_ROOT / "source_manifest.json"),
        sensor_sha256=run.sha(source_folder / "sensor.pt"), sensor_matrix_sha256=run.sha(source_folder / "highpass_operator.json"),
        training_seed=settings.seed, n_train=len(tx), n_validation=len(vx), crop=64,
        loss="MSE sparse error / shared training RMS", inference="nonoverlapping 64x64 network tiles; shared fixed Phi and PhiT=Phi transpose; linear output replaces upstream image-range tanh for unbounded error range",
        test_images_or_metrics_used_for_selection=False))
    trials = []
    for index, lr in enumerate((1e-4, 3e-4)):
        run.study.core.set_seed(settings.seed)
        model = CSformerError(sensor_device).to(device)
        trial = dict(lr=lr)
        checkpoint_path = output / f"csformer_trial{index}.pt"
        # train_one expects (target, input); the network receives the noisy
        # image and learns to predict the sparse corruption in shared-scale
        # units.
        saved = run.train_one(model, "csformer", ty, tx, vy, vx, settings, trial, checkpoint_path)
        trials.append(dict(trial=index, lr=lr, validation_mse=saved["validation_mse"],
                           best_epoch=saved["best_epoch"], epochs=saved["epochs_completed"],
                           parameter_count=saved["parameter_count"], checkpoint=str(checkpoint_path),
                           checkpoint_sha256=run.sha(checkpoint_path)))
        print("CSFORMER_TRIAL", json.dumps(trials[-1]), flush=True)
        del model, saved
        torch.cuda.empty_cache()
    chosen = min(trials, key=lambda row: row["validation_mse"])
    checkpoint = torch.load(chosen["checkpoint"], map_location="cpu", weights_only=True)
    model = CSformerError(sensor_device).to(device)
    model.load_state_dict(checkpoint["state"])
    val_rows = evaluate_csformer(model, manifest["validation_selected"], settings, sensor_device, scale)
    photo_score = {k: float(np.mean([r[k] for r in val_rows])) for k in ("psnr", "ssim", "mse", "raw_psnr", "raw_mse")}
    selection = dict(method="csformer", selected_trial=chosen["trial"], checkpoint=chosen["checkpoint"],
                     checkpoint_sha256=chosen["checkpoint_sha256"], train_patch_validation_mse=chosen["validation_mse"],
                     full_validation_photos=photo_score, trials=trials)
    run.save(output / "csformer_selection.json", selection)
    run.csvsave(output / "csformer_validation_photos.csv", val_rows)
    print("CSFORMER_SELECTED", json.dumps(selection), flush=True)


@torch.no_grad()
def csformer_predict(model, z, sensor, scale):
    h, w = z.shape[-2:]
    padded = F.pad(z, (0, (-w) % 64, 0, (-h) % 64), mode="reflect")
    tiles = F.unfold(padded, kernel_size=64, stride=64).transpose(1, 2).reshape(-1, 1, 64, 64)
    predictions = []
    for begin in range(0, len(tiles), 4):
        predictions.append(model(tiles[begin:begin + 4].to(sensor["phi"].device)))
    pred_tiles = torch.cat(predictions, 0).flatten(1)
    estimate = F.fold(pred_tiles.T.unsqueeze(0), padded.shape[-2:], kernel_size=64, stride=64)
    return estimate[..., :h, :w] * scale


def evaluate_csformer(model, photos, options, sensor, scale, output=None, seed=2025):
    rows = []
    for photo in photos:
        truth_np = run.gray(photo["path"])
        h, w = truth_np.shape
        padded = np.pad(truth_np, ((0, (-h) % 16), (0, (-w) % 16)), mode="reflect")
        x = torch.from_numpy(padded.copy())[None, None]
        noise_seed = seed + int(run.hashlib.sha256(photo["id"].encode()).hexdigest()[:7], 16)
        for cond in condition_list():
            z, _ = observation(x, options, noise_seed, cond["probability"], cond["amplitude"])
            estimate = csformer_predict(model, z.to(sensor["phi"].device), sensor, scale).cpu().squeeze().numpy()
            restored = z.squeeze().numpy() - estimate
            row = dict(image=photo["id"], seed=seed, method="csformer", **cond,
                       **run.images.image_metrics(restored[:h, :w], truth_np))
            rows.append(row)
            if output and cond["probability"] == .02 and cond["amplitude"] == .5:
                destination = output / "reconstructions" / f"seed_{seed}" / photo["id"]
                destination.mkdir(parents=True, exist_ok=True)
                np.save(destination / "csformer_raw.npy", restored[:h, :w])
                if not (destination / "noisy_raw.npy").exists():
                    np.save(destination / "noisy_raw.npy", z.squeeze().numpy()[:h, :w])
        print("CSFORMER_TEST", photo["id"], flush=True)
    return rows


def bg_denoise(r, noise_sd, probability, amplitude):
    """Exact scalar MMSE denoiser and derivative for Bernoulli-Gaussian prior."""
    var = amplitude * amplitude
    tau2 = max(noise_sd * noise_sd, 1e-12)
    gain = var / (var + tau2)
    logodds = (math.log(probability / (1 - probability)) +
               .5 * math.log(tau2 / (var + tau2)) +
               .5 * r.square() * (1 / tau2 - 1 / (var + tau2)))
    active = torch.sigmoid(logodds)
    denoised = gain * active * r
    derivative = gain * active + gain * active * (1 - active) * r.square() * (1 / tau2 - 1 / (var + tau2))
    return denoised, derivative


def damp_recover(measurement, H, settings, probability, amplitude, params, scale):
    """Block-separable AMP with a sparse-prior MMSE denoiser and Onsager term."""
    m, n = H.shape
    # Normalize H so its entries have the standard AMP variance 1/m.
    A = H * math.sqrt(n / m)
    # experiment.measure already divides by the shared training-global scale.
    y = measurement * math.sqrt(n / m)
    batch, _, gh, gw = y.shape
    y = y.permute(0, 2, 3, 1).reshape(-1, m)
    estimate = torch.zeros((len(y), n), device=y.device, dtype=y.dtype)
    residual = y.clone()
    for _ in range(params["iterations"]):
        pseudo = estimate + residual @ A
        sigma = float(residual.square().mean().sqrt().item())
        denoised, deriv = bg_denoise(pseudo, sigma * params["noise_factor"],
                                     params["prior_probability"], params["prior_amplitude"] / scale)
        div = deriv.mean()
        residual_next = y - denoised @ A.T + residual * (n / m) * div
        estimate = params["damping"] * denoised + (1 - params["damping"]) * estimate
        residual = params["damping"] * residual_next + (1 - params["damping"]) * residual
        if not torch.isfinite(estimate).all() or float(estimate.abs().max()) > 1e5:
            return torch.zeros((batch, 1, gh * 16, gw * 16), device=y.device)
    blocks = (estimate * scale).reshape(batch, gh, gw, 16, 16).permute(0, 1, 3, 2, 4).reshape(batch, 1, gh * 16, gw * 16)
    return blocks


def tune_damp(validation_photos, options, sensor, scale, output):
    H = sensor["phi"].to("cuda")
    candidates = []
    grid = [(p, a, nf, damping, iterations)
            for p in (.01, .02, .04) for a in (.3, .5, .7)
            for nf in (.8, 1., 1.2) for damping in (.5, 1.) for iterations in (15,)]
    for idx, (prior_p, prior_a, noise_factor, damping, iterations) in enumerate(grid):
        values = []
        params = dict(prior_probability=prior_p, prior_amplitude=prior_a, noise_factor=noise_factor,
                      damping=damping, iterations=iterations)
        for photo in validation_photos:
            x_np = run.gray(photo["path"])
            h, w = x_np.shape
            padded = np.pad(x_np, ((0, (-h) % 16), (0, (-w) % 16)), mode="reflect")
            x = torch.from_numpy(padded.copy())[None, None]
            noise_seed = options.seed + int(run.hashlib.sha256(photo["id"].encode()).hexdigest()[:7], 16)
            z, _ = observation(x, options, noise_seed, .02, .5)
            y = experiment.measure(z.to("cuda"), sensor)
            ehat = damp_recover(y, H, options, .02, .5, params, scale).cpu().squeeze().numpy()
            pred = z.squeeze().numpy() - ehat
            values.append(run.images.image_metrics(pred[:h, :w], x_np)["mse"])
        score = float(np.mean(values))
        candidates.append(dict(**params, validation_mse=score))
        if (idx + 1) % 12 == 0:
            print("DAMP_TUNE", idx + 1, len(grid), "best", min(r["validation_mse"] for r in candidates), flush=True)
    candidates.sort(key=lambda r: r["validation_mse"])
    selection = dict(method="D-AMP, exact Bernoulli-Gaussian MMSE denoiser", selected=candidates[0], all_candidates=candidates,
                     validation_photos=[r["id"] for r in validation_photos], test_metrics_used=False,
                     caveat="A prior-aware D-AMP adaptation for sparse corruption; not BM3D-D-AMP's natural-image-CS protocol.")
    run.save(output / "damp_selection.json", selection)
    return selection["selected"]


def evaluate_damp(photos, options, sensor, scale, params, output, seed=2025):
    rows, H = [], sensor["phi"].to("cuda")
    for photo in photos:
        x_np = run.gray(photo["path"])
        h, w = x_np.shape
        padded = np.pad(x_np, ((0, (-h) % 16), (0, (-w) % 16)), mode="reflect")
        x = torch.from_numpy(padded.copy())[None, None]
        noise_seed = seed + int(run.hashlib.sha256(photo["id"].encode()).hexdigest()[:7], 16)
        for cond in condition_list():
            z, _ = observation(x, options, noise_seed, cond["probability"], cond["amplitude"])
            y = experiment.measure(z.to("cuda"), sensor)
            ehat = damp_recover(y, H, options, cond["probability"], cond["amplitude"], params, scale).cpu().squeeze().numpy()
            restored = z.squeeze().numpy() - ehat
            rows.append(dict(image=photo["id"], seed=seed, method="damp", **cond,
                             **run.images.image_metrics(restored[:h, :w], x_np)))
            if cond["probability"] == .02 and cond["amplitude"] == .5:
                destination = output / "reconstructions" / f"seed_{seed}" / photo["id"]
                destination.mkdir(parents=True, exist_ok=True)
                np.save(destination / "damp_raw.npy", restored[:h, :w])
        print("DAMP_TEST", photo["id"], flush=True)
    return rows
