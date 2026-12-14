"""Create/verify ZIP64 installer payloads without overwriting existing outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import zipfile
from pathlib import Path

TRAILER = struct.Struct("<8sQQQQ")
MAGIC = b"LPSETUP2"


def create_archive(source: Path, output: Path) -> None:
    if not (source / "LyricPulse.exe").is_file() or not (source / "_internal").is_dir():
        raise RuntimeError("Not a standalone LyricPulse bundle")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source).as_posix())
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC validation failed: {bad}")


def assemble(launcher: Path, gui: Path, payload: Path, output: Path) -> None:
    gui_offset = launcher.stat().st_size
    gui_size = gui.stat().st_size
    app_offset = gui_offset + gui_size
    app_size = payload.stat().st_size
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        for part in (launcher, gui, payload):
            with part.open("rb") as source:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
        destination.write(TRAILER.pack(MAGIC, gui_offset, gui_size, app_offset, app_size))
    print(json.dumps(verify(output), indent=2))


def verify(path: Path) -> dict:
    with path.open("rb") as stream:
        size = path.stat().st_size
        stream.seek(-TRAILER.size, 2)
        magic, gui_offset, gui_size, app_offset, app_size = TRAILER.unpack(stream.read(TRAILER.size))
        if magic != MAGIC or gui_offset + gui_size != app_offset or app_offset + app_size != size - TRAILER.size:
            raise RuntimeError("Installer trailer/offset validation failed")
        stream.seek(0)
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"file": path.name, "size": size, "sha256": sha256,
            "gui_offset": gui_offset, "gui_size": gui_size, "payload_offset": app_offset, "payload_size": app_size}


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("zip")
    archive.add_argument("source", type=Path)
    archive.add_argument("output", type=Path)
    assembly = commands.add_parser("assemble")
    for name in ("launcher", "gui", "payload", "output"):
        assembly.add_argument(name, type=Path)
    verification = commands.add_parser("verify")
    verification.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "zip":
        create_archive(args.source, args.output)
    elif args.command == "assemble":
        assemble(args.launcher, args.gui, args.payload, args.output)
    else:
        print(json.dumps(verify(args.path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
