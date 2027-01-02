"""Unpack a downloaded zip into a new folder of its own, after checking it.

    uv run --no-sync python -I scripts/local/unzip_checked.py "C:/Users/<me>/Downloads/m5.zip" artifacts/colab/<stamp>

A download is data from outside: the archive is tested first (`testzip`), no member may leave the
target folder (absolute paths, `..`), and the target must not exist yet or be empty, so that two
downloads never mix. Run it with `-I` so that nothing beside the script is imported.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def unpack(source: Path, target: Path) -> tuple[int, int]:
    """Returns the number of entries and their unpacked size in bytes."""
    target = target.resolve()
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} exists and is not empty: give a new folder")
    with zipfile.ZipFile(source) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise SystemExit(f"{source.name}: member {bad} is corrupt")
        for name in archive.namelist():
            parts = Path(name).parts
            inside = (target / name).resolve().is_relative_to(target)
            if name.startswith(("/", "\\")) or ".." in parts or not inside:
                raise SystemExit(f"{source.name}: member {name!r} would leave the target folder")
        target.mkdir(parents=True, exist_ok=True)
        archive.extractall(target)
        return len(archive.namelist()), sum(info.file_size for info in archive.infolist())


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    entries, size = unpack(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"{entries} entries, {size / 1e6:.1f} MB -> {Path(sys.argv[2]).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
