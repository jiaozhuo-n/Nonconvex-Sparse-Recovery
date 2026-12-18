"""Shared DCT basis and clipped/unclipped image-quality metrics."""
import math
import numpy as np
from skimage.metrics import structural_similarity

def dct_basis(block_size):
    k = np.arange(block_size, dtype=np.float64)[:, None]
    j = np.arange(block_size, dtype=np.float64)[None, :]
    one = np.sqrt(2 / block_size) * np.cos(np.pi * (j + 0.5) * k / block_size)
    one[0] /= math.sqrt(2)
    return np.kron(one, one).astype(np.float32)

def image_metrics(prediction, target):
    # Same physical pixel range for every model. Report raw values as well.
    clipped = np.clip(prediction, 0, 1)
    mse_raw = float(np.mean((prediction.astype(np.float64) - target) ** 2))
    mse = float(np.mean((clipped.astype(np.float64) - target) ** 2))
    return {"psnr": -10 * math.log10(max(mse, 1e-20)),
            "ssim": float(structural_similarity(target, clipped, data_range=1.0,
                                                 gaussian_weights=True, sigma=1.5,
                                                 use_sample_covariance=False)),
            "mse": mse, "raw_psnr": -10 * math.log10(max(mse_raw, 1e-20)),
            "raw_mse": mse_raw,
            "out_of_range_fraction": float(np.mean((prediction < 0) | (prediction > 1)))}
