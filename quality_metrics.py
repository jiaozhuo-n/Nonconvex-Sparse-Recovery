"""Evaluate saved floating-point restorations; no training or inference.

FSIM follows FeatureSIM.m, Version 1.0, by Lin Zhang, Lei Zhang,
Xuanqin Mou, and David Zhang (copyright 2010), including automatic
downsampling and the original phasecong2 parameters/noise compensation.
The original FSIM software permits educational/research use without fee;
commercial adaptation requires the original authors' permission.
Source: https://cslinzhang.github.io/home/FSIM/Files/FeatureSIM.m

Phase congruency adaptation: copyright 1996-2009 Peter Kovesi.
Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the Software),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software. THE SOFTWARE IS
PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE. The parent FSIM implementation's research-use conditions apply.

GMSD follows the authors' GMSD.m, with T=170 and sample map deviation.
Source: https://www4.comp.polyu.edu.hk/~cslzhang/IQA/GMSD/GMSD.m
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fft2, ifft2, ifftshift
from scipy.signal import convolve2d

from image_utils import image_metrics

HERE = Path(__file__).resolve().parent
METHODS = ("proposed", "alepom", "nestd", "usbnet", "csformer", "damp")
LABELS = dict(proposed="Proposed", alepom="ALePOM", nestd="NesTD-Net",
              usbnet="USB-Net", csformer="CSformer", damp="D-AMP")
METRICS = ("psnr", "ssim", "fsim", "gmsd", "mae", "mse",
           "rmse", "bad_pixel_percent")
VERSION = "author-matlab-port-v1"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def conv_same(image, kernel):
    """MATLAB conv2(A,B,'same'), including even-kernel crop alignment."""
    full = convolve2d(image, kernel, mode="full", boundary="fill", fillvalue=0)
    r, c = kernel.shape[0] // 2, kernel.shape[1] // 2
    return full[r:r + image.shape[0], c:c + image.shape[1]]


def downsample(image, factor):
    if factor == 1:
        return image
    return conv_same(image, np.ones((factor, factor)) / factor**2)[::factor, ::factor]


def gradient_magnitude(image, kernel):
    return np.hypot(conv_same(image, kernel), conv_same(image, kernel.T))


def frequency_axis(length):
    if length % 2:
        return np.arange(-(length - 1) // 2, (length - 1) // 2 + 1) / (length - 1)
    return np.arange(-length // 2, length // 2) / length


@lru_cache(maxsize=4)
def phase_filters(shape):
    rows, cols = shape
    x, y = np.meshgrid(frequency_axis(cols), frequency_axis(rows))
    radius_center = np.hypot(x, y)
    lowpass = ifftshift(1 / (1 + (radius_center / .45)**30))
    radius = ifftshift(radius_center)
    theta = ifftshift(np.arctan2(-y, x))
    radius[0, 0] = 1
    radial = []
    for scale in range(4):
        center = 1 / (6 * 2**scale)
        component = np.exp(-np.log(radius / center)**2 / (2 * np.log(.55)**2)) * lowpass
        component[0, 0] = 0
        radial.append(component)
    orientations = []
    theta_sigma = np.pi / 4 / 1.2
    for orient in range(4):
        angle = orient * np.pi / 4
        ds = np.sin(theta) * np.cos(angle) - np.cos(theta) * np.sin(angle)
        dc = np.cos(theta) * np.cos(angle) + np.sin(theta) * np.sin(angle)
        distance = np.abs(np.arctan2(ds, dc))
        spread = np.exp(-distance**2 / (2 * theta_sigma**2))
        filters = [item * spread for item in radial]
        impulse_sum = np.zeros(shape, dtype=np.float64)
        for item in filters:
            impulse_sum += ifft2(item).real * math.sqrt(rows * cols)
        # Equivalent to 2*sum_s(h_s^2) + 4*sum_{s<t}(h_s*h_t).
        noise_coefficient = 2 * np.sum(impulse_sum**2)
        filter_energy = np.sum(filters[0]**2)
        orientations.append((filters, float(noise_coefficient), float(filter_energy)))
    return orientations


def phase_congruency(image):
    image_fft = fft2(image)
    all_energy = np.zeros_like(image, dtype=np.float64)
    all_amplitude = np.zeros_like(image, dtype=np.float64)
    for filters, noise_coefficient, filter_energy in phase_filters(image.shape):
        responses = [ifft2(image_fft * component) for component in filters]
        sum_even = sum(response.real for response in responses)
        sum_odd = sum(response.imag for response in responses)
        amplitude = sum(np.abs(response) for response in responses)
        magnitude = np.hypot(sum_even, sum_odd) + .0001
        mean_even, mean_odd = sum_even / magnitude, sum_odd / magnitude
        energy = np.zeros_like(image, dtype=np.float64)
        for response in responses:
            even, odd = response.real, response.imag
            energy += even * mean_even + odd * mean_odd - np.abs(even * mean_odd - odd * mean_even)
        median_energy = np.median(np.abs(responses[0])**2)
        noise_power = (-median_energy / np.log(.5)) / filter_energy
        tau = math.sqrt(max(0., noise_power * noise_coefficient / 2))
        threshold = (tau * math.sqrt(np.pi / 2) + 2 * tau * math.sqrt(2 - np.pi / 2)) / 1.7
        all_energy += np.maximum(energy - threshold, 0)
        all_amplitude += amplitude
    return np.divide(all_energy, all_amplitude, out=np.zeros_like(all_energy), where=all_amplitude > 0)


def fsim_features(image):
    # MATLAB round for positive values (Python round uses ties-to-even).
    factor = max(1, int(math.floor(min(image.shape) / 256 + .5)))
    luminance = downsample(np.asarray(image, dtype=np.float64) * 255, factor)
    scharr = np.array([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=np.float64) / 16
    return phase_congruency(luminance), gradient_magnitude(luminance, scharr)


def fsim(reference_features, distorted_features):
    pc1, gradient1 = reference_features
    pc2, gradient2 = distorted_features
    pc_similarity = (2 * pc1 * pc2 + .85) / (pc1**2 + pc2**2 + .85)
    gradient_similarity = (2 * gradient1 * gradient2 + 160) / (gradient1**2 + gradient2**2 + 160)
    weights = np.maximum(pc1, pc2)
    if np.sum(weights) <= 0:
        raise ValueError("FSIM is undefined for a pair with no phase-congruency weight.")
    return float(np.sum(pc_similarity * gradient_similarity * weights) / np.sum(weights))


def gmsd_features(image):
    luminance = downsample(np.asarray(image, dtype=np.float64) * 255, 2)
    prewitt = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64) / 3
    return gradient_magnitude(luminance, prewitt)


def gmsd(gradient1, gradient2):
    similarity = (2 * gradient1 * gradient2 + 170) / (gradient1**2 + gradient2**2 + 170)
    return float(np.std(similarity, ddof=1))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(summaries, columns):
    headers = ["Method"] + [column[1] for column in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in summaries:
        cells = [row["label"]]
        for key, _, scale, decimals in columns:
            cells.append(f'{row[key + "_mean"] * scale:.{decimals}f} ± {row[key + "_sample_std"] * scale:.{decimals}f}')
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


