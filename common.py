"""Common training and data utilities for the six-method image experiment."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
import image_utils as images
import recovery_model as core
import sparse_models as ext
from official_adapters import make_external, VENDOR
HERE = Path(__file__).resolve().parent
METHODS = ("alepom", "proposed", "nestd", "usbnet")
LABELS = dict(alepom="ALePOM", proposed="Proposed", nestd="NesTD-Net", usbnet="USB-Net", csformer="CSformer", damp="D-AMP")

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def csvsave(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def crops(photos, count, side, seed):
    rng = np.random.default_rng(seed)
    photos = [gray(row["path"]) for row in photos]
    result = []
    for _ in range(count):
        photo = photos[int(rng.integers(len(photos)))]
        top = int(rng.integers(photo.shape[0] - side + 1))
        left = int(rng.integers(photo.shape[1] - side + 1))
        patch = photo[top:top + side, left:left + side]
        patch = np.rot90(patch, int(rng.integers(4)))
        if rng.random() < .5:
            patch = np.fliplr(patch)
        result.append(patch.copy())
    return torch.from_numpy(np.array(result)[:, None])

@torch.no_grad()
def validation(model, x, y, batch):
    model.eval()
    mse = 0.
    for begin in range(0, len(x), batch):
        pred = model(y[begin:begin + batch])
        value = (pred - x[begin:begin + batch]).square().sum()
        mse += float(value)
    return mse / x.numel()

def train_one(model, method, x, y, vx, vy, options, trial, path):
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state"])
        return saved
    parameters = [p for p in model.parameters() if p.requires_grad]
    learning_rate = torch.tensor(trial["lr"], device=x.device)
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, capturable=True, foreach=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.5, patience=12, min_lr=trial["lr"] / 128)
    initial = validation(model, vx, vy, options.batch)
    best, best_epoch, state = initial, 0, cpu_state(model)
    order_generator = torch.Generator(device=x.device).manual_seed(options.seed + 31000)
    static_x, static_y = x[:options.batch].clone(), y[:options.batch].clone()
    started, history, graph = time.perf_counter(), [], None
    model.train()
    if options.cuda_graphs:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(static_y) - static_x).square().mean()
                loss.backward()
                optimizer.step()
        torch.cuda.current_stream().wait_stream(stream)
        del loss
        model.load_state_dict(state)
        for optimizer_state in optimizer.state.values():
            for value in optimizer_state.values():
                if torch.is_tensor(value):
                    value.zero_()
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=False)
        with torch.cuda.graph(graph):
            optimizer.zero_grad(set_to_none=False)
            static_loss = (model(static_y) - static_x).square().mean()
            static_loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
    for epoch in range(1, options.epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=order_generator, device=x.device)
        total = 0.
        for begin in range(0, len(x), options.batch):
            indices = order[begin:begin + options.batch]
            if graph is not None:
                static_x.copy_(x[indices])
                static_y.copy_(y[indices])
                graph.replay()
                value = static_loss
            else:
                optimizer.zero_grad(set_to_none=True)
                value = (model(y[indices]) - x[indices]).square().mean()
                value.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                optimizer.step()
            total += float(value.detach()) * len(indices)
        error = validation(model, vx, vy, options.batch)
        scheduler.step(error)
        if not math.isfinite(error):
            raise ValueError(f"Nonfinite validation error: {method} epoch {epoch}")
        if error < best:
            best, best_epoch, state = error, epoch, cpu_state(model)
        history.append(dict(epoch=epoch, train_mse=total / len(x), validation_mse=error,
                            best_mse=best, lr=float(optimizer.param_groups[0]["lr"])))
        csvsave(path.with_suffix(".csv"), history)
        if epoch == 1 or epoch % 10 == 0:
            print(f"TRAIN {method} epoch={epoch}/{options.epochs} val={error:.8g} "
                  f"best={best:.8g}@{best_epoch} lr={history[-1]['lr']:.3g} "
                  f"seconds={time.perf_counter()-started:.1f}", flush=True)
        if epoch >= options.min_epochs and epoch - best_epoch >= options.patience:
            break
    model.load_state_dict(state)
    record = dict(state=state, trial=trial, validation_mse=best, best_epoch=best_epoch,
                  epochs_completed=epoch, history=history, initial_validation_mse=initial,
                  seconds=time.perf_counter() - started,
                  parameter_count=sum(p.numel() for p in parameters))
    torch.save(record, path)
    return record

def gray(path):
    path = Path(path)
    if not path.is_absolute():
        path = HERE / path
    with Image.open(path) as image:
        return np.array(image.convert("L"), dtype=np.float32) / 255.

def development(options):
    manifest = read(HERE / "data/development_manifest.json")
    rows = {key: manifest[key] for key in ("train_selected", "validation_selected")}
    for split in rows.values():
        for photo in split:
            photo["path"] = str((HERE / photo["path"]).resolve())
            if sha(photo["path"]) != photo["sha256"]:
                raise ValueError("Development photograph checksum changed")
    return rows


from types import SimpleNamespace

def model_args(options, n, m, trial):
    return SimpleNamespace(layers=options.layers, n=n, m=m, lstm_hidden=64,
        theta_init=trial["theta"], gamma_init=trial["gamma"],
        eta_ratio_init=trial["q"], beta_init=0.5, beta_scale=0.5,
        theta_adapt_scale=trial.get('theta_adapt_scale',0.5),
        q_adapt_scale=trial.get('q_adapt_scale',1.0),
        gamma_adapt_scale=trial.get('gamma_adapt_scale',0.35),
        train_nonzero_prob=0.1)

def cpu_state(model):
    return {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
