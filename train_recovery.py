"""Sparse impulse recovery using only the highest-frequency DCT measurements."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import sparse_corruption as experiment

BASE_SENSOR = experiment.sensor_for


def highpass_sensor(options, folder, device, scale):
    marker = folder / "highpass_operator.json"
    source_hash = experiment.run.sha(Path(__file__))
    specification = dict(rule="Highest radial-frequency DCT rows, independent of clean image values",
                         source_sha256=source_hash, version="highest-frequency-v1")
    if marker.exists() and experiment.run.read(marker) != specification:
        raise ValueError("High-pass design changed")
    sensor = BASE_SENSOR(options, folder, device, scale)
    block = options.block
    ordered = [i * block + j for _, i, j in sorted(
        (i * i + j * j, i, j) for i in range(block) for j in range(block))]
    selected = ordered[-round(block ** 2 * options.rate):]
    basis = experiment.run.images.dct_basis(block)
    H = torch.as_tensor(basis[selected].copy(), device=device)
    sensor.update(phi=H, A=H, B=H.T / H.square().sum(0).clamp_min(1e-8)[:, None],
                  dct_frequency_indices=selected)
    target = folder / "sensor.pt"
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in sensor.items()}, target)
    experiment.run.save(marker, specification)
    return sensor



run = experiment.run
BASE_MODEL = experiment.make_model

def make_model(method, sensor, options, trial):
    model = BASE_MODEL(method, sensor, options, trial)
    if method == "nestd":
        model.network.At.requires_grad_(True)
    return model

def main():
    if "--output" not in sys.argv:
        raise ValueError("Specify an output folder for the new training run.")
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    marker = dict(wrapper_sha256=run.sha(Path(__file__)),
        physical_forward_operator="Fixed and identical for every method",
        nestd_decoder="Published At remains trainable; initialized as H transpose")
    run.save(output / "trainable_decoder_protocol.json", marker)
    experiment.sensor_for = highpass_sensor
    experiment.make_model = make_model
    experiment.VERSION = "natural-highpass-impulse-trainable-decoder-v1"
    experiment.main()

if __name__ == "__main__":
    main()
