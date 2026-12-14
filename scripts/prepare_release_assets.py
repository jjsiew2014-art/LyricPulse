"""Stage platform-native FFmpeg tools and redistributable CJK fonts.

Run with the release interpreter before PyInstaller. Never silently replace an
existing tool/font: a changed artifact requires explicit review. No AI weights
are included. The generated manifest records the exact staged SHA-256 hashes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_COMMIT = "165c01b46ea533872e002e0785ff17e44f6d97d8"
FONT_BASE = f"https://raw.githubusercontent.com/notofonts/noto-cjk/{FONT_COMMIT}/Sans"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_new(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "LyricPulse-release-assets"})
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(40 * 1024 * 1024 + 1)
    if len(data) > 40 * 1024 * 1024:
        raise RuntimeError(f"Unexpected oversized asset: {url}")
    if target.suffix == ".otf" and not data.startswith(b"OTTO"):
        raise RuntimeError(f"Not an OpenType font: {url}")
    if target.name == "OFL.txt" and b"SIL OPEN FONT LICENSE" not in data:
        raise RuntimeError(f"Font license verification failed: {url}")
    with target.open("xb") as f:
        f.write(data)


def main() -> int:
    records = []
    bin_dir = ROOT / "packaging" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    for name in ("ffmpeg", "ffprobe"):
        target = bin_dir / (name + suffix)
        source = shutil.which(name)
        if not target.exists():
            if not source:
                raise RuntimeError(f"Install native {name} before staging release assets")
            shutil.copy2(source, target)
        if sys.platform != "win32":
            target.chmod(target.stat().st_mode | 0o111)
        result = subprocess.run([str(target), "-version"], capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=15,
                                creationflags=0x08000000 if sys.platform == "win32" else 0)
        if result.returncode:
            raise RuntimeError(f"Native {name} failed: {result.stderr}")
        records.append({"path": str(target.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": digest(target), "version": result.stdout.splitlines()[0]})
    licenses = ROOT / "packaging" / "licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    if suffix:
        source = shutil.which("ffmpeg")
        if source:
            license_source = Path(source).resolve().parent.parent / "LICENSE"
            target = licenses / "FFmpeg-LICENSE.txt"
            if license_source.is_file() and not target.exists():
                shutil.copy2(license_source, target)
    for weight in ("Regular", "Bold"):
        url = f"{FONT_BASE}/OTF/TraditionalChinese/NotoSansCJKtc-{weight}.otf"
        target = ROOT / "packaging" / "fonts" / f"NotoSansCJKtc-{weight}.otf"
        download_new(url, target)
        records.append({"path": str(target.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": digest(target), "source": url})
    license_url = f"https://raw.githubusercontent.com/notofonts/noto-cjk/{FONT_COMMIT}/LICENSE"
    download_new(license_url, licenses / "OFL.txt")
    manifest = ROOT / "packaging" / "assets-manifest.json"
    manifest.write_text(json.dumps({"platform": sys.platform, "assets": records},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
