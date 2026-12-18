"""Gaussian sparse recovery: comparison, ablation, and paper figures."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plot", "compare", "ablation"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-b", action="store_true",
                        help="Use the archived analytical matrices from the companion ZIP")
    args = parser.parse_args()
    output = (args.output or ROOT / "runs" / f"gaussian_{args.action}").resolve()
    if args.action == "plot":
        from plots import plot_full_result, read_csv
        output.mkdir(parents=True, exist_ok=True)
        ref = HERE / "reference"
        plot_full_result(read_csv(ref / "comparison.csv"), read_csv(ref / "layers.csv"), output, "10_40")
        return
    options = ["--output-dir", str(output), "--device", args.device]
    if args.reuse_b:
        if args.action != "compare":
            parser.error("--reuse-b is available for the archived ten-model comparison.")
        from assets import extract_gaussian_matrices
        extract_gaussian_matrices(output)
        options.append("--reuse-b")
    if args.action == "ablation":
        import paper_all_experiments_m200 as ablation
        sys.argv = [ablation.__file__, *options]
        ablation.main()
    else:
        import external_sparse_recovery_comparison_2025 as comparison
        comparison.CLASSICAL_METHODS = tuple(
            name for name in comparison.CLASSICAL_METHODS if name not in {"omp", "cosamp"})
        comparison.METHODS = comparison.LOCAL_METHODS + comparison.CLASSICAL_METHODS + comparison.LEARNED_METHODS
        sys.argv = [comparison.__file__, *options]
        comparison.main()


if __name__ == "__main__":
    main()

