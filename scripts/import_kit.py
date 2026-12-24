"""Validate and privately extract the official Kaggle ZIP without running its code."""

import argparse
import hashlib
import json
import shutil
import stat
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

if __package__:
    from .check_kit import DATA, DOWNLOAD, check
else:
    from check_kit import DATA, DOWNLOAD, check


def validate_member(entry):
    name = entry.filename
    kind = stat.S_IFMT(entry.external_attr >> 16)
    if (entry.orig_filename != name or "\\" in name or PureWindowsPath(name).drive
            or any(part in ("", ".", "..") for part in name.removesuffix("/").split("/"))):
        raise ValueError(f"Unsafe ZIP path: {name!r}")
    if kind and kind != (stat.S_IFDIR if entry.is_dir() else stat.S_IFREG):
        raise ValueError(f"ZIP links and special files are unsupported: {name!r}")
    if entry.flag_bits & 1:
        raise ValueError("Encrypted ZIP entries are unsupported.")


def import_kit(path, project=DATA.parent):
    data, logs = project / "data", project / "logs"
    dest, report = data / "official", logs / "kit.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular ZIP file at {path}")
    for directory in (data, logs):
        if directory.is_symlink():
            raise ValueError(f"Refusing a symlinked directory: {directory}")
        directory.mkdir(mode=0o700, exist_ok=True)
    for output in (dest, report):
        if output.is_symlink() or output.exists():
            raise FileExistsError(f"Preserving existing {output}")

    check(path)
    # Stage on the same filesystem as the final directory. Failed CRC checks
    # or name collisions leave the source untouched and no partial kit behind.
    with TemporaryDirectory(dir=data) as tmp, path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        stage = Path(tmp) / "contents"
        stage.mkdir(mode=0o700)
        with ZipFile(stream) as archive:
            members = archive.infolist()
            for member in members:
                validate_member(member)
            files = [m for m in members if not m.is_dir()]
            size = sum(m.file_size for m in files)
            if size > shutil.disk_usage(data).free:
                raise OSError("Insufficient free space for the uncompressed ZIP.")
            for member in files:
                out = stage / member.filename
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, out.open("xb") as target:
                    shutil.copyfileobj(source, target)

        kit = stage / check(stage)
        if any(not (stage / m.filename).is_relative_to(kit) for m in files):
            raise ValueError("Unexpected files outside the kit root.")
        summary = {"sha256": digest, "files": len(files), "uncompressed_bytes": size}
        with report.open("x", encoding="utf-8") as log:
            try:
                log.write(json.dumps(summary, indent=2) + "\n")
                log.flush()
                if dest.is_symlink() or dest.exists():
                    raise FileExistsError(f"Preserving existing {dest}")
                kit.rename(dest)
            except BaseException:
                report.unlink()
                raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="Official competition ZIP")
    args = parser.parse_args()
    path = args.path
    if path is None:
        path = next((p for p in (DATA / DOWNLOAD.name, DOWNLOAD) if p.is_file()), None)
        if path is None:
            parser.exit(1, f"No {DOWNLOAD.name} found in {DATA} or {DOWNLOAD.parent}.\n")
    try:
        summary = import_kit(path)
    except (BadZipFile, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Kit import failed: {exc}\n")
    print(f"Imported {summary['files']} files to {DATA / 'official'}. See logs/kit.json.")


if __name__ == "__main__":
    main()
