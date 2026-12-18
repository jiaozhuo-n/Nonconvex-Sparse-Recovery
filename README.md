# Adaptive Nonconvex Deep Unfolding

Reproduction code for the paper's Gaussian sparse recovery and Kodak24 sparse-corruption restoration experiments.

- `gaussian/` contains the ten-method comparison, four-variant ablation, and reference data for the SER plots.
- `image_restoration/` contains the 23 image methods, their shared corruption and measurement code, and the paper figures and metrics. The full-image, CSformer, and AMP evaluation paths preserve their original geometry. The other 17 methods share one training and patch inference loop.
- `recovery_model.py` is the shared proposed-model implementation.
- `runs/` is created by the commands below.

Install Python 3.11+ and the dependencies. Training and image model evaluation use CUDA. Use a PyTorch build appropriate for your GPU. The original expanded image runs used Python 3.14.3 and PyTorch 2.11.0+cu130.

```sh
python -m pip install -r requirements.txt
```

Run commands from the repository root.

## Gaussian sparse recovery

```sh
python -m gaussian plot
python -m gaussian compare --device cuda
python -m gaussian ablation --device cuda
```

The plot command uses the archived results for the ten paper methods and 10–40 dB SNR. The train commands use M=200, N=500, 16 layers, and seeds 2025–2027. Compare can reuse the original frozen analytical matrices when the companion assets ZIP is next to the repository or in its root. Pass `--reuse-b` to the compare command.

## Natural-image restoration

```sh
python -m image_restoration list
python -m image_restoration plot
python -m image_restoration.prepare_inputs all
python assets.py /path/to/Nonconvex-Sparse-Recovery-assets.zip
python -m image_restoration evaluate --methods proposed,alepom
python -m image_restoration train --methods cppnet,hunet
python -m image_restoration montage
python -m image_restoration metrics
```

Omit `--methods` to train or evaluate all 23 methods. The scatter plots only need the bundled table CSV. Montage requires Kodak24 and the saved arrays for four photographs. Use `prepare_inputs kodak` and `assets.py … --only montage` for that case. Metric recomputation uses all 24 Kodak images and saved arrays. Evaluation uses selected weights. The assets installer reads the original companion ZIP and places the needed files at their new paths.

The data manifests record the BSDS500 development selections and Kodak24 test list. The upstream sources are downloaded at the recorded revisions and checked by file hash. If a network download fails, place the upstream files in a local cache by source name and use `python -m image_restoration.prepare_inputs upstream --source-cache <directory>`. They follow their original distribution terms. See `image_restoration/data/sources.json`.

The Kodak24 main condition uses seed 2025, corruption probability 0.02, amplitude standard deviation 0.5, and a common 128 × 256 high-frequency DCT operator. The table uses mean and sample standard deviation across 24 photographs, conditional on the single training seed. D-AMP uses a scalar Bernoulli–Gaussian MMSE denoiser. LEPR is the percentage of pixels with absolute error above 0.05 after clipping. The reference scores come from the archived experiment. Retraining can vary by environment and CUDA behavior. The archived CASNet selection retained a finite checkpoint before a later numerical failure.

