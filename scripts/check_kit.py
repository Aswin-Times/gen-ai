"""Check the structure of a local GGA kit without executing or extracting it."""

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
DOWNLOAD = Path.home() / "Downloads" / "generalist-gaming-agent.zip"
REQUIRED = ("gga/protocol.py", "gga/game.py", "kaggle_evaluation/gga/gga_inference_server.py")


def check(path):
    if path.is_dir():
        names = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
    else:
        with ZipFile(path) as archive:
            names = {item.filename for item in archive.infolist() if not item.is_dir()}
    marker = REQUIRED[0]
    roots = [n[:-len(marker)] for n in names if n == marker or n.endswith("/" + marker)]
    if len(roots) != 1:
        raise ValueError(f"Expected one {marker} under {path}, found {len(roots)}.")
    root, = roots
    missing = [p for p in REQUIRED if root + p not in names]
    missing += [d for d in ("assets/", "kit/wheels/")
                if not any(n.startswith(root + d) for n in names)]
    if missing:
        raise ValueError("Missing " + ", ".join(missing))
    return root or "."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", help="Official zip or extracted directory")
    args = parser.parse_args()
    path = args.path
    if path is None:
        locations = (DATA / DOWNLOAD.name, DOWNLOAD)
        path = DATA if any(DATA.rglob("gga/protocol.py")) else next(
            (p for p in locations if p.is_file()), None)
        if path is None:
            parser.exit(1, f"No kit found under {DATA} or at {DOWNLOAD}.\n"
                        "Download from https://www.kaggle.com/competitions/generalist-gaming-agent/data\n")
    try:
        root = check(path)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Kit check failed: {exc}\n")
    print(f"Expected paths present in {path}, root {root}. No game executed.")


if __name__ == "__main__":
    main()
