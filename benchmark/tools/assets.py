"""Install declared assets without overwriting local files."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
from stat import S_ISREG
import tarfile
import tempfile
import zlib

from benchmark import ROOT
from benchmark.tools.asset_layout import MANIFEST, inventory, load_asset_manifest, rewrite_mdl, rewrite_usd_layers


def safe_path(root, relative):
    return _path_under(Path(root).resolve(), relative)


def _path_under(root, relative):
    """Resolve a member inside an already resolved root."""
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError(f"Asset path escapes its root: {relative}")
    return path


def _missing_assets(root, records):
    missing = {}
    for relative, meta in records.items():
        target = _path_under(root, relative)
        try:
            mode = target.stat().st_mode
        except FileNotFoundError:
            missing[relative] = meta
        else:
            if not S_ISREG(mode):
                raise FileExistsError(f"Asset destination is not a regular file: {target}")
    return missing


def import_bundle(source, records, root=ROOT):
    """Copy missing assets and preserve every existing local file."""
    root = Path(root).resolve()
    missing = _missing_assets(root, records)
    if not missing:
        return 0
    source = Path(source).resolve()
    inputs = {}
    source_names = {}
    for relative, meta in missing.items():
        source_name = relative
        path = _path_under(source, source_name)
        if not path.exists() and "source_path" in meta:
            source_name = meta["source_path"]
            path = _path_under(source, source_name)
        if not S_ISREG(path.stat().st_mode):
            raise ValueError(f"Asset source is not a regular file: {path}")
        inputs[relative] = path
        source_names[relative] = source_name

    # Same-named layers can still contain old references. Retain legacy
    # rewriting if the selected paths cannot distinguish the two layouts.
    current_layout = (
        all(relative == name for relative, name in source_names.items())
        and any(meta.get("source_path", relative) != relative for relative, meta in missing.items())
    )

    with tempfile.TemporaryDirectory() as staging:
        staging_root = Path(staging).resolve()
        usd_layers = []
        for relative, meta in missing.items():
            path = inputs[relative]
            suffix = path.suffix.lower()
            source_name = source_names[relative]
            if (not current_layout and source_name == meta.get("source_path")
                    and suffix in {".usd", ".usda", ".usdc", ".mdl"}):
                converted = _path_under(staging_root, relative)
                converted.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, converted)
                if suffix == ".mdl":
                    rewrite_mdl(converted, source_name)
                else:
                    usd_layers.append((str(converted), source_name))
                inputs[relative] = converted
        rewrite_usd_layers(usd_layers)
        copied = 0
        for relative in missing:
            target = _path_under(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                shutil.copyfile(inputs[relative], temporary)
                # Publish a complete file without replacing concurrent writes.
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    raise FileExistsError(f"Refusing to replace existing asset: {target}") from None
                copied += 1
            finally:
                temporary.unlink(missing_ok=True)
    return copied


def fetch_bundle(provider, records, manifest):
    """Use one TacMind asset dataset mirror; upstream model origins are not downloads."""
    spec = manifest["providers"][provider]
    root = Path(ROOT).resolve()
    records = _missing_assets(root, records)
    if not records:
        return 0
    local_dir = safe_path(root / "tmp/asset-downloads" / provider, spec["repo_id"])
    # Materialize files locally: hub cache snapshots may use symlinks to blobs
    # outside their root, which the checked importer deliberately rejects.
    local_dir.mkdir(parents=True, exist_ok=True)
    archive = spec["archive"]["path"]
    if provider == "huggingface":
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(repo_id=spec["repo_id"], repo_type="dataset",
                                     revision=spec["revision"], allow_patterns=[archive],
                                     local_dir=str(local_dir))
    else:
        from modelscope.hub.snapshot_download import dataset_snapshot_download
        snapshot = dataset_snapshot_download(dataset_id=spec["repo_id"], revision=spec["revision"],
                                             allow_file_pattern=[archive], local_dir=str(local_dir))
    return import_archive(safe_path(snapshot, archive), records, local_dir)


def import_archive(path, records, temporary_root):
    """Stage declared regular files in one pass and verify the archive before installing."""
    with (tempfile.TemporaryDirectory(dir=temporary_root) as directory,
          gzip.open(path, "rb") as compressed,
          tarfile.open(fileobj=compressed, mode="r|") as bundle):
        temporary = Path(directory).resolve()
        aliases = {}
        for name, meta in records.items():
            source_name = meta.get("source_path", name)
            if source_name in aliases:
                raise ValueError(f"Conflicting asset archive path: {source_name}")
            aliases[source_name] = name
        expected = set(records) | aliases.keys()
        for name in expected:
            _path_under(temporary, name)
        extracted = set()
        for member in bundle:
            if member.name not in expected:
                continue
            if member.name in extracted or not member.isfile():
                raise ValueError(f"Invalid or duplicate asset archive member: {member.name}")
            bundle.extract(member, temporary, filter="data")
            extracted.add(member.name)
        # Tar ends at its first empty header. Consume the padding and verify the gzip trailer.
        while compressed.read(1024 * 1024):
            pass
        missing = {source for source, target in aliases.items() if source not in extracted and target not in extracted}
        if missing:
            raise FileNotFoundError(f"Missing asset archive members: {', '.join(sorted(missing))}")
        return import_bundle(temporary, records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "fetch", "import"))
    parser.add_argument("--group", action="append", choices=("tracked", "prepared", "extra"))
    parser.add_argument("--source", type=Path, help="Bundle directory containing assets/, for import")
    parser.add_argument("--provider", choices=("huggingface", "modelscope"), default="huggingface")
    args = parser.parse_args(argv)
    manifest = load_asset_manifest(MANIFEST)
    groups = args.group or list(manifest["groups"])
    if args.action == "list":
        print(json.dumps({name: {k: v for k, v in manifest['groups'][name].items() if k != 'files'}
                          for name in groups}, indent=2))
        return
    if args.action == "import" and args.source is None:
        parser.error("import requires --source pointing to a bundle containing assets/")
    try:
        records = inventory(groups, manifest)
        if args.action == "fetch":
            copied = fetch_bundle(args.provider, records, manifest)
        else:
            copied = import_bundle(args.source, records)
    except (OSError, ValueError, KeyError, ImportError, tarfile.TarError, EOFError, zlib.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Installed {copied} assets.")


if __name__ == "__main__":
    main()
