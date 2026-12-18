"""Shared Kodak observation conditions and four-network inference."""
import numpy as np
import torch
from PIL import Image
import sparse_corruption as experiment
run = experiment.run
PRIMARY_PROBABILITY = .02
PRIMARY_AMPLITUDE = .5

def conditions():
    rows = [dict(family="probability", probability=p, amplitude=PRIMARY_AMPLITUDE)
            for p in (.005, .01, .02, .04)]
    rows += [dict(family="amplitude", probability=PRIMARY_PROBABILITY, amplitude=a)
             for a in (.3, .7)]
    return rows

def observation(x, settings, seed, probability, amplitude):
    z, error = experiment.corrupt(x, settings, seed, probability)
    error_scaled = error * (amplitude / PRIMARY_AMPLITUDE)
    return z - error + error_scaled, error_scaled

@torch.no_grad()
def evaluate(model, photos, sensor, options, record, output):
    rows = []
    model.eval()
    for photo in photos:
        truth = run.gray(photo["path"])
        height, width = truth.shape
        block = options.block
        padded = np.pad(truth, ((0, -height % block), (0, -width % block)), mode="reflect")
        x = torch.from_numpy(padded.copy())[None, None]
        seed = record["seed"] + int(run.hashlib.sha256(photo["id"].encode()).hexdigest()[:7], 16)
        for condition in conditions():
            z, _ = observation(x, options, seed, condition["probability"], condition["amplitude"])
            error = model(experiment.measure(z, sensor)).squeeze().cpu().numpy() * sensor["scale"]
            restored = (z.squeeze().numpy() - error)[:height, :width]
            noisy = z.squeeze().numpy()[:height, :width]
            rows.append(dict(image=photo["id"], seed=record["seed"], method=record["method"],
                             **condition, **run.images.image_metrics(restored, truth)))
            if condition["probability"] == PRIMARY_PROBABILITY and condition["amplitude"] == PRIMARY_AMPLITUDE:
                destination = output / "reconstructions" / f'seed_{record["seed"]}' / photo["id"]
                destination.mkdir(parents=True, exist_ok=True)
                np.save(destination / f'{record["method"]}_raw.npy', restored)
                Image.fromarray(np.round(np.clip(restored, 0, 1) * 255).astype(np.uint8)).save(
                    destination / f'{record["method"]}.png')
                if record["method"] == "alepom":
                    np.save(destination / "noisy_raw.npy", noisy)
                    Image.fromarray(np.round(np.clip(noisy, 0, 1) * 255).astype(np.uint8)).save(
                        destination / "noisy.png")
        print("PHOTO", record["seed"], record["method"], photo["id"], flush=True)
    return rows
