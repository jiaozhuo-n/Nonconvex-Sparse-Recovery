"""Fetch the exact benchmark photos and upstream model source files."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import base64
from io import BytesIO
from zipfile import ZipFile
import json
from pathlib import Path
import shutil
from http.client import IncompleteRead
from time import sleep
import tarfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT
BSDS_URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "paper-reproduction"})
            with urlopen(request, timeout=90) as response:
                return response.read()
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            sleep(1 + attempt)

def matches(path, expected):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == expected

def save(path, content, expected):
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT.parent)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".download")
    temp.write_bytes(content)
    temp.replace(path)

def upstream(source, cache=None):
    repo, revision = source["repository"], source["commit"]
    destination = ROOT.parent / source["destination"]
    pending = [item for item in source["files"]
               if not matches(destination / item["path"], item["sha256"])]
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    payload = None
    if pending and cache is None and source["kind"] == "blob":
        try:
            payload = fetch(url)
        except (OSError, IncompleteRead):
            pass
    archive_files = {}
    if payload is not None:
        with ZipFile(BytesIO(payload)) as archive:
            files_by_path = {name.split("/", 1)[1]: name for name in archive.namelist() if "/" in name}
            for item in pending:
                name = item["path"]
                if name in files_by_path:
                    archive_files[name] = archive.read(files_by_path[name])
    # Runners read the same provenance that is used for the verified download.
    if "provenance" in source:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "source_manifest.json").write_text(
            json.dumps(source["provenance"], indent=2), encoding="utf-8")
    for item in pending:
        name, expected = item["path"], item["sha256"]
        local = cache / destination.name / name if cache is not None else None
        content = local.read_bytes() if local is not None and local.is_file() else archive_files.get(name)
        if content is None:
            if source["kind"] == "blob":
                url = f"https://api.github.com/repos/{repo}/git/blobs/{item['git_blob_sha1']}"
                content = base64.b64decode(json.loads(fetch(url))["content"])
            else:
                url = f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
                content = fetch(url)
        # Some original Git checkouts used Windows text line endings.
        lf = content.replace(b"\\r\\n", b"\\n")
        for candidate in (content, lf, lf.replace(b"\\n", b"\\r\\n")):
            if sha256(candidate).hexdigest() == expected:
                save(destination / name, candidate, expected)
                break
        else:
            raise ValueError(f"Upstream hash mismatch: {repo}/{name}")

def kodak(photo):
    path = IMAGE_ROOT / photo["path"]
    if not matches(path, photo["sha256"]):
        save(path, fetch(photo["source"]), photo["sha256"])

def bsds(archive):
    manifest = load(IMAGE_ROOT / "data/development_manifest.json")
    pending = {}
    for split in ("train_selected", "validation_selected"):
        for photo in manifest[split]:
            path = IMAGE_ROOT / photo["path"]
            if not matches(path, photo["sha256"]):
                pending[("val" if path.parent.name == "validation" else path.parent.name) + "/" + path.name] = (path, photo["sha256"])
    if not pending:
        return
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        temp = archive.with_name(archive.name + ".download")
        with urlopen(BSDS_URL, timeout=120) as response, temp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temp.replace(archive)
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            key = "/".join(member.name.split("/")[-2:])
            if member.isfile() and "/images/" in member.name and key in pending:
                path, expected = pending.pop(key)
                with source.extractfile(member) as handle:
                    save(path, handle.read(), expected)
    if pending:
        raise ValueError(f"Missing BSDS photos: {sorted(pending)}")

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("all", "upstream", "kodak", "bsds"), nargs="?", default="all")
    parser.add_argument("--source-cache", type=Path, help="Optional directory of local upstream files, grouped by source name")
    parser.add_argument("--bsds-archive", type=Path, default=IMAGE_ROOT / "data/BSR_bsds500.tgz")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.target in ("all", "upstream"):
            list(pool.map(lambda source: upstream(source, args.source_cache), load(ROOT / "data/sources.json")))
        if args.target in ("all", "kodak"):
            list(pool.map(kodak, load(IMAGE_ROOT / "data/test_manifest.json")["images"]))
    if args.target in ("all", "bsds"):
        bsds(args.bsds_archive)
    print("Input files verified.")

if __name__ == "__main__":
    main()

