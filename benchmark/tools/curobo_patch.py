"""Prepare the pinned cuRobo checkout before installing it."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from benchmark import ROOT


def prepare_checkout(source):
    source = Path(source).expanduser().resolve()
    manifest = ROOT / "benchmark/config/dependency_sources.json"
    spec = json.loads(manifest.read_text())["curobo"]
    git = ["git", "-C", str(source)]
    result = subprocess.run([*git, "rev-parse", "--show-toplevel", "HEAD"],
                            check=True, capture_output=True, text=True)
    checkout, commit = result.stdout.splitlines()
    if Path(checkout) != source or commit != spec["source_checkout_commit"]:
        raise ValueError(f"Expected a cuRobo checkout at {spec['source_checkout_commit']}: {source}")

    patches = []
    for entry in spec["patches"]:
        patch = ROOT / entry["file"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"cuRobo patch checksum mismatch: {patch}")
        patches.append(str(patch))

    applied = subprocess.run([*git, "apply", "--reverse", "--check", *patches], capture_output=True)
    if applied.returncode:
        subprocess.run([*git, "apply", *patches], check=True, capture_output=True, text=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "third_party/curobo",
                        help="Path to the pinned source checkout. Defaults to third_party/curobo.")
    args = parser.parse_args(argv)
    try:
        prepare_checkout(args.source)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"cuRobo checkout is ready to install at {args.source.expanduser().resolve()}")


if __name__ == "__main__":
    main()
