"""Training and inference for the paper’s full-image and 64-pixel recovery methods."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
METHODS = ("alepom", "proposed", "nestd", "usbnet", "csformer", "damp")
FOUR_NETWORKS = METHODS[:4]
LABELS = dict(alepom="ALePOM", proposed="Proposed", nestd="NesTD-Net", usbnet="USB-Net", csformer="CSformer", damp="D-AMP")

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

def checkpoint_path(directory, selection):
    path = Path(selection["checkpoint"])
    return path if path.is_absolute() else directory / path

def freeze_checkpoints(directory):
    records = []
    for method in METHODS[:-1]:
        if not (directory / f"{method}_selection.json").exists():
            continue
        selection = read(directory / f"{method}_selection.json")
        checkpoint = checkpoint_path(directory, selection)
        if sha(checkpoint) != selection["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint changed: {method}")
        records.append(dict(method=method, checkpoint=checkpoint.name, sha256=sha(checkpoint)))
    write_json(directory / "CHECKPOINTS.json", dict(methods=list(METHODS), seed=2025,
        sensor_sha256=sha(directory / "sensor.pt"), selected=records))

def train_selected(directory, methods):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Training uses the original CUDA training implementation; a CUDA GPU is required.")
    directory.mkdir(parents=True, exist_ok=True)
    networks = [method for method in methods if method in FOUR_NETWORKS]
    # CSformer and AMP also use the high-pass calibration produced by the
    # neural recovery setup. Initialize the sensor without training a network.
    if networks or not (directory / "sensor.pt").exists():
        subprocess.run([sys.executable, str(HERE / "train_recovery.py"),
                        "--output", str(directory), "--methods", ",".join(networks)],
                       cwd=str(HERE), check=True)
    if {"csformer", "damp"} & set(methods):
        import csformer_amp as extra
    import common as run
    settings = SimpleNamespace(**run.read(directory / "protocol.json")["settings"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    if "csformer" in methods:
        extra.train_csformer(directory, directory)
    sensor = {key: value.to("cuda") if torch.is_tensor(value) else value
              for key, value in torch.load(directory / "sensor.pt", map_location="cpu", weights_only=True).items()}
    if "damp" in methods:
        extra.tune_damp(run.development(settings)["validation_selected"], settings, sensor, float(sensor["scale"]), directory)
    freeze_checkpoints(directory)

def evaluate_selected(directory, output, methods):
    import numpy as np
    import torch
    import common as run
    import train_recovery as strong
    import observations as evaluation
    if {"csformer", "damp"} & set(methods):
        import csformer_amp as extra
    if not torch.cuda.is_available():
        raise RuntimeError("The original full-resolution inference implementation requires a CUDA GPU.")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    protocol_path = directory / "protocol.json"
    if not protocol_path.exists() and directory == HERE / "checkpoints":
        protocol_path = HERE / "data/protocol.json"
    settings = SimpleNamespace(**run.read(protocol_path)["settings"])
    if settings.seed != 2025:
        raise ValueError("The supplied six-model plotting protocol is the declared seed-2025 experiment.")
    audit = read(directory / "CHECKPOINTS.json")
    if sha(directory / "sensor.pt") != audit["sensor_sha256"]:
        raise ValueError("The shared sensing matrix or normalization changed.")
    for item in audit["selected"]:
        if item["method"] not in methods:
            continue
        if sha(directory / item["checkpoint"]) != item["sha256"]:
            raise ValueError(f"Checkpoint checksum failed: {item['method']}")
    sensor = {key: value.to("cuda") if torch.is_tensor(value) else value
              for key, value in torch.load(directory / "sensor.pt", map_location="cpu", weights_only=True).items()}
    manifest = read(HERE / "data/test_manifest.json")
    for photo in manifest["images"]:
        if sha(HERE / photo["path"]) != photo["sha256"]:
            raise ValueError(f"Test photograph changed: {photo['id']}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "test_manifest.json", manifest)
    photos = manifest["images"]
    rows = []
    for method in FOUR_NETWORKS:
        if method not in methods:
            continue
        selection = read(directory / f"{method}_selection.json")
        checkpoint = torch.load(checkpoint_path(directory, selection), map_location="cpu", weights_only=True)
        model = strong.make_model(method, sensor, settings, checkpoint["trial"])
        model.load_state_dict(checkpoint["state"])
        own = evaluation.evaluate(model, photos, sensor, settings, dict(seed=2025, method=method), output)
        rows.extend(own)
        run.save(output / "completed" / f"2025_{method}.json", own)
        del model, checkpoint
        torch.cuda.empty_cache()
    if "csformer" in methods:
        selection = read(directory / "csformer_selection.json")
        checkpoint = torch.load(checkpoint_path(directory, selection), map_location="cpu", weights_only=True)
        model = extra.CSformerError(sensor).to("cuda")
        model.load_state_dict(checkpoint["state"])
        model.eval()
        with torch.no_grad():
            own = extra.evaluate_csformer(model, photos, settings, sensor, float(sensor["scale"]), output, seed=2025)
        rows.extend(own)
        run.save(output / "completed/2025_csformer.json", own)
        del model, checkpoint
        torch.cuda.empty_cache()
    if "damp" in methods:
        params = read(directory / "damp_selection.json")["selected"]
        with torch.no_grad():
            own = extra.evaluate_damp(photos, settings, sensor, float(sensor["scale"]), params, output, seed=2025)
        rows.extend(own)
        run.save(output / "completed/2025_damp.json", own)
    expected = {(2025, photo["id"], method, condition["family"], condition["probability"], condition["amplitude"])
                for photo in photos for method in methods for condition in evaluation.conditions()}
    actual = [(row["seed"], row["image"], row["method"], row["family"], row["probability"], row["amplitude"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Missing or duplicate six-method inference results.")
    if not all(np.isfinite(row[key]) for row in rows for key in ("psnr", "ssim", "mse", "raw_psnr", "raw_mse")):
        raise ValueError("Nonfinite image restoration metric.")
    run.csvsave(output / "all_runs.csv", rows)
    write_json(output / "evaluation_protocol.json", dict(methods=list(methods), seed=2025,
        checkpoint_manifest_sha256=sha(directory / "CHECKPOINTS.json"),
        common_observations=True, image_count=24, record_count=len(rows),
        metric_summary="Per-photograph mean and sample standard deviation; not training-seed variation."))

