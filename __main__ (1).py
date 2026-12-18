"""Natural-image sparse-corruption restoration and paper figures."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import csv
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RUNS = ROOT / "runs"


def labels():
    with (HERE / "reference/summary.csv").open(encoding="utf-8-sig", newline="") as file:
        return {row["method"]: row["label"] for row in csv.DictReader(file)}


def run_models(args, names):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This action requires a CUDA-enabled PyTorch installation and a CUDA GPU.")
    import baseline_experiment as base
    import patch_experiment as patch

    selected = [name for name in names if name in base.METHODS]
    tiled = [name for name in names if name in patch.METHODS]
    output = (args.output or RUNS / f"image_{args.action}").resolve()
    if selected:
        weights = HERE / "checkpoints"
        if args.action == "train":
            weights = output / "checkpoints"
            base.train_selected(weights, selected)
        base.evaluate_selected(weights, output / "full_image", selected)
    if tiled:
        opts = SimpleNamespace(**vars(args))
        opts.output = output / "patches"
        if args.action == "train":
            for method in tiled:
                opts.worker = method
                patch.worker(opts)
                torch.cuda.empty_cache()
        else:
            patch.evaluate_saved(tiled, opts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "plot", "montage", "metrics", "train", "evaluate"))
    parser.add_argument("--methods", default="all", help="Comma-separated IDs shown by the list command")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--epochs", type=int, default=300, help="Patch-based models")
    parser.add_argument("--min-epochs", type=int, default=120, help="Patch-based models")
    parser.add_argument("--patience", type=int, default=60, help="Patch-based models")
    parser.add_argument("--trials", type=int, choices=(1, 2), default=2, help="Patch-based models")
    args = parser.parse_args()
    available = labels()
    if args.action == "list":
        for name, label in available.items():
            print(f"{name:<18} {label}")
    elif args.action in ("plot", "montage"):
        import plots
        if args.output is not None:
            plots.OUT = args.output.resolve()
        (plots.scatter if args.action == "plot" else plots.montage)()
    elif args.action == "metrics":
        import paper_metrics
        if args.output is not None:
            paper_metrics.OUT = args.output.resolve()
        paper_metrics.main()
    else:
        names = list(available) if args.methods == "all" else list(dict.fromkeys(
            name.strip() for name in args.methods.split(",") if name.strip()))
        unknown = set(names) - available.keys()
        if not names or unknown:
            parser.error(f"Choose valid methods from the list command. Unknown: {sorted(unknown)}")
        if any(value is not None and value < 1 for value in (args.eval_batch, args.microbatch)):
            parser.error("Batch sizes must be positive.")
        run_models(args, names)


if __name__ == "__main__":
    main()

