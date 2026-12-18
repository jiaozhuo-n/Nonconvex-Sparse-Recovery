"""Install required files from the original companion assets ZIP."""
from pathlib import Path
import argparse
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "image_restoration"
ARCHIVE_NAME = "Nonconvex-Sparse-Recovery-assets.zip"
OLD_IMAGE = "natural_image_tip_comparison"
PATCH_GROUPS = ("additional_2018_2022_20261027", "additional_new_ten_20261027", "additional_ten_20261027")


def transfer(archive, name, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".extracting")
    with archive.open(name) as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    temp.replace(target)


def image_destination(name):
    parts = name.split("/")
    if parts[:2] == ["natural_image_six_models", "checkpoints"]:
        return IMAGE / "checkpoints" / parts[-1]
    if parts[:2] == [OLD_IMAGE, "impulse_full_decoder_2025"]:
        return IMAGE / "data" / parts[-1]
    if parts[:2] == [OLD_IMAGE, PATCH_GROUPS[0]] and parts[-1] == "shared_data.pt":
        return IMAGE / "data/shared_data.pt"
    if parts[:2] == [OLD_IMAGE, "confirmation_complete_2025"]:
        return IMAGE / "assets/reconstructions" / parts[-2] / parts[-1]
    if parts[0] == OLD_IMAGE and parts[1] in PATCH_GROUPS and parts[2] == "results_full_2025":
        if parts[3] == "reconstructions":
            return IMAGE / "assets/reconstructions" / parts[-2] / parts[-1]
        return IMAGE / "assets/checkpoints" / parts[-2] / parts[-1]
    if parts[0] == "image_figures":
        method = {"CPP-Net": "cppnet", "HUNet": "hunet"}[parts[1]]
        if name.endswith(".pt"):
            return IMAGE / "assets/checkpoints" / method / parts[-1]
        image = parts[-1].removesuffix("_raw.npy")
        return IMAGE / "assets/reconstructions" / image / f"{method}_raw.npy"
    return None


def extract_gaussian_matrices(output):
    archive_path = ROOT / ARCHIVE_NAME
    if not archive_path.is_file():
        archive_path = ROOT.parent / ARCHIVE_NAME
    with ZipFile(archive_path) as archive:
        for seed in (2025, 2026, 2027):
            filename = f"B_m200_seed{seed}.pt"
            name = "gaussian/weights/" + filename
            transfer(archive, name, output / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--only", choices=("all", "checkpoints", "montage"), default="all")
    args = parser.parse_args()
    montage_images = {"kodim15", "kodim12", "kodim07", "kodim23"}
    montage_names = {"proposed", "alepom", "hunet", "usbnet", "cppnet", "nestd", "csformer", "noisy"}
    count = 0
    with ZipFile(args.archive) as archive:
        for name in archive.namelist():
            target = image_destination(name)
            if target is None:
                continue
            if args.only == "checkpoints" and target.suffix != ".pt":
                continue
            if args.only == "montage" and (target.parent.name not in montage_images
                    or target.stem.removesuffix("_raw") not in montage_names):
                continue
            transfer(archive, name, target)
            count += 1
    if not count:
        raise ValueError("No matching paper assets found in the supplied ZIP.")
    print(f"Installed {count} files.")


if __name__ == "__main__":
    main()

