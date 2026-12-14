"""Convert LyricPulse_logo.png into a multi-resolution Vista+ PNG-in-ICO file."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def build_ico(src_png: Path, dst_ico: Path, sizes: tuple[int, ...] = ICON_SIZES) -> None:
    app = QGuiApplication.instance() or QGuiApplication([])
    _ = app
    src = QImage(str(src_png))
    if src.isNull():
        raise RuntimeError(f"Failed to load source PNG: {src_png}")
    src = src.convertToFormat(QImage.Format.Format_ARGB32)

    png_blobs: list[tuple[int, bytes]] = []
    for sz in sizes:
        canvas = QImage(sz, sz, QImage.Format.Format_ARGB32)
        canvas.fill(Qt.GlobalColor.transparent)
        scaled = src.scaled(
            sz,
            sz,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        p = QPainter(canvas)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage((sz - scaled.width()) // 2, (sz - scaled.height()) // 2, scaled)
        p.end()

        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if not canvas.save(buf, "PNG"):
            raise RuntimeError(f"Failed to encode {sz}x{sz} PNG frame")
        png_blobs.append((sz, bytes(buf.data())))

    count = len(png_blobs)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries = bytearray()
    payload = bytearray()

    for sz, blob in png_blobs:
        w_byte = 0 if sz >= 256 else sz
        h_byte = 0 if sz >= 256 else sz
        entries += struct.pack(
            "<BBBBHHII",
            w_byte,
            h_byte,
            0,  # color count
            0,  # reserved
            1,  # planes
            32,  # bpp
            len(blob),
            offset,
        )
        payload += blob
        offset += len(blob)

    dst_ico.parent.mkdir(parents=True, exist_ok=True)
    dst_ico.write_bytes(header + bytes(entries) + bytes(payload))


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(__file__).resolve().parent.parent
    src = Path(args[0]) if len(args) >= 1 else root / "LyricPulse_logo.png"
    dst = Path(args[1]) if len(args) >= 2 else root / "packaging" / "LyricPulse.ico"
    build_ico(src, dst)
    print(f"Generated multi-res ICO ({dst.stat().st_size} bytes): {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
