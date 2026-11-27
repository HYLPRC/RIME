"""Fetch the verified upstream LncTarD split or check locally prepared data."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/benchmarks.json"
BIOPATHNET = "b051a9003a1363b5655cdb7dfdad60609c0e4fe3"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(manifest))
    parser.add_argument("--directory", type=Path, help="Verify files in a different directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-biopathnet", type=Path, help="Copy files from a BioPathNet checkout")
    source.add_argument("--download", action="store_true", help="Fetch the verified LncTarD files")
    args = parser.parse_args()
    directory = args.directory or ROOT / args.dataset
    if (args.download or args.from_biopathnet) and args.dataset != "data/lnctardppi":
        parser.error("Automatic retrieval is available for data/lnctardppi")
    if args.download or args.from_biopathnet:
        directory.mkdir(parents=True, exist_ok=True)
    errors = []
    for filename, record in manifest[args.dataset].items():
        path = directory / filename
        if args.download and not path.exists():
            url = f"https://raw.githubusercontent.com/emyyue/BioPathNet/{BIOPATHNET}/{args.dataset}/{filename}"
            with urlopen(url, timeout=60) as response:
                contents = response.read()
            if hashlib.sha256(contents).hexdigest() != record["sha256"]:
                raise SystemExit(f"Unexpected upstream file checksum: {url}")
            with path.open("xb") as stream:
                stream.write(contents)
        if args.from_biopathnet and not path.exists():
            source_file = args.from_biopathnet / args.dataset / filename
            if not source_file.is_file() or digest(source_file) != record["sha256"]:
                raise SystemExit(f"Missing or mismatched source: {source_file}")
            with source_file.open("rb") as source_stream, path.open("xb") as destination:
                shutil.copyfileobj(source_stream, destination)
        if not path.is_file():
            errors.append(f"Missing {path}")
        elif digest(path) != record["sha256"]:
            errors.append(f"SHA-256 mismatch for {path}")
        else:
            print(f"Verified {path}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
