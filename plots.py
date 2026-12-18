"""Plot the paper Gaussian comparisons with the archived styling."""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    "alepom",
    "proposed",
    "ista",
    "fista",
    "iht",
    "ssrnn_2025",
    "structured_sbl_2025",
    "sbcs_net",
    "sbl_unfold_2025",
    "deepcsnet",
)

STYLES = {
    "alepom": ("ALePOM", "#1f77b4", "o"),
    "proposed": ("Proposed", "#d62728", "s"),
    "ista": ("ISTA", "#9467bd", "v"),
    "fista": ("FISTA", "#8c564b", "^"),
    "iht": ("IHT", "#e377c2", "<"),
    "ssrnn_2025": ("SSRNN-2025", "#17becf", "D"),
    "structured_sbl_2025": ("Structured-SBL", "#2ca02c", "X"),
    "sbcs_net": ("SBCS-Net", "#ff7f0e", "*"),
    "sbl_unfold_2025": ("SBL-Unfold-2025", "#1b9e77", "h"),
    "deepcsnet": ("DeepCSnet", "#a65628", "8"),
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def remove_omp(rows):
    return [row for row in rows if row.get("method") in METHODS]


def plot_family(aggregate, output_dir, family, metric, ylabel, filename):
    rows = [row for row in aggregate if row["family"] == family]
    labels = list(dict.fromkeys(row["plot_label"] for row in rows))
    if not labels:
        return
    if family == "snr":
        labels.sort(key=float)

    figure, axis = plt.subplots(figsize=(12.0, 6.0))
    x = np.arange(len(labels), dtype=float)
    for method in METHODS:
        selected = {
            row["plot_label"]: row
            for row in rows
            if row["method"] == method
        }
        missing = [label for label in labels if label not in selected]
        if missing:
            raise ValueError(f"Missing {method} rows for {family}: {missing}")
        means = [float(selected[label][f"{metric}_mean"]) for label in labels]
        errors = [float(selected[label][f"{metric}_ci95"]) for label in labels]
        label, color, marker = STYLES[method]
        axis.errorbar(
            x,
            means,
            yerr=errors,
            label=label,
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=4,
            capsize=3,
        )

    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=25)
    axis.set_xlabel(family)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / f"{filename}.png", dpi=200)
    figure.savefig(output_dir / f"{filename}.pdf")
    plt.close(figure)


def plot_in_distribution(aggregate, output_dir, filename):
    rows = [
        row for row in aggregate
        if row["family"] == "in_distribution"
        and row["condition"] == "train_distribution"
    ]
    rows.sort(key=lambda row: METHODS.index(row["method"]))
    if not rows:
        return

    figure, axis = plt.subplots(figsize=(13.0, 6.0))
    x = np.arange(len(rows), dtype=float)
    values = [float(row["ser_db_mean"]) for row in rows]
    errors = [float(row["ser_db_ci95"]) for row in rows]
    colors = [STYLES[row["method"]][1] for row in rows]
    bars = axis.bar(x, values, yerr=errors, color=colors, alpha=0.9, capsize=4)
    axis.set_xticks(x)
    axis.set_xticklabels(
        [row["method_label"] for row in rows],
        rotation=30,
        ha="right",
    )
    axis.set_ylabel("SER (dB)")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    figure.tight_layout()
    figure.savefig(output_dir / f"{filename}.png", dpi=200)
    figure.savefig(output_dir / f"{filename}.pdf")
    plt.close(figure)


def plot_layers(layer_rows, output_dir, filename):
    rows = [
        row for row in layer_rows
        if row["family"] == "in_distribution"
        and row["condition"] == "train_distribution"
    ]
    if not rows:
        return

    figure, axis = plt.subplots(figsize=(10.5, 5.6))
    for method in METHODS:
        method_rows = sorted(
            [row for row in rows if row["method"] == method],
            key=lambda row: int(row["layer"]),
        )
        if not method_rows:
            continue
        x = np.asarray([int(row["layer"]) for row in method_rows])
        y = np.asarray([float(row["ser_db_mean"]) for row in method_rows])
        errors = np.asarray([float(row["ser_db_ci95"]) for row in method_rows])
        label, color, marker = STYLES[method]
        axis.plot(
            x,
            y,
            label=label,
            color=color,
            marker=marker,
            linewidth=1.6,
            markersize=4,
        )
        axis.fill_between(x, y - errors, y + errors, color=color, alpha=0.08)

    axis.set_xlabel("Unfolded layer")
    axis.set_ylabel("SER (dB)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / f"{filename}.png", dpi=200)
    figure.savefig(output_dir / f"{filename}.pdf")
    plt.close(figure)


def plot_full_result(aggregate, layers, output_dir, snr_suffix):
    plot_in_distribution(
        aggregate,
        output_dir,
        f"in_distribution_ser_10_models_without_omp",
    )
    plot_layers(
        layers,
        output_dir,
        f"layer_wise_ser_10_models_without_omp",
    )
    plot_family(
        aggregate, output_dir, "sparsity", "ser_db", "SER (dB)",
        "ser_sparsity_10_models_without_omp",
    )
    plot_family(
        aggregate, output_dir, "snr", "ser_db", "SER (dB)",
        f"ser_snr_{snr_suffix}_10_models_without_omp",
    )
    plot_family(
        aggregate, output_dir, "amplitude", "ser_db", "SER (dB)",
        "ser_amplitude_10_models_without_omp",
    )
    plot_family(
        aggregate, output_dir, "sparsity", "support_f1", "Support F1",
        "support_f1_sparsity_10_models_without_omp",
    )
    plot_family(
        aggregate, output_dir, "snr", "support_f1", "Support F1",
        f"support_f1_snr_{snr_suffix}_10_models_without_omp",
    )
