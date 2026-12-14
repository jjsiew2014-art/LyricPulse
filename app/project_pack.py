from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from app.presets import normalize_style_preset

try:
    import karaoke_pybridge  # type: ignore
except ImportError:
    karaoke_pybridge = None


MEDIA_ASSET_KEYS = (
    ("audio_path", "audio"),
    ("vocal_stem_path", "stems"),
    ("instrumental_audio_path", "stems"),
    ("background_media_path", "background"),
    ("source_media_path", "source"),
)


def _snapshot_sqlite_db(src_db: Path, dst_db: Path) -> None:
    """Safely copies a live SQLite WAL database into a consistent standalone snapshot."""
    src_conn = sqlite3.connect(str(src_db))
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def export_kpack(
    project: dict,
    output_kpack_path: str | Path,
    db_path: Optional[str | Path] = None,
    extra_files: Optional[List[str]] = None,
) -> Path:
    """
    Packages a karaoke project, its style preset, `.kproj` SQLite snapshot,
    referenced audio/background media, and optional font files into a portable `.kpack` archive.
    """
    out_path = Path(output_kpack_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    proj_copy = copy.deepcopy(project)
    proj_copy["style_preset"] = normalize_style_preset(proj_copy.get("style_preset") or {})
    bundled_assets: Dict[str, str] = {}
    bundled_extras: List[str] = []

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        used_arc_names = {"manifest.json", "project.json", "style.kstyle.json", "project.kproj"}

        def _unique_arc(folder: str, filename: str) -> str:
            cand = f"{folder}/{filename}"
            idx = 1
            stem = Path(filename).stem
            suffix = Path(filename).suffix
            while cand in used_arc_names:
                cand = f"{folder}/{stem}_{idx}{suffix}"
                idx += 1
            used_arc_names.add(cand)
            return cand

        bundled_files: Dict[Path, str] = {}
        for key, folder in MEDIA_ASSET_KEYS:
            val = proj_copy.get(key)
            if val and Path(val).is_file():
                src = Path(val).resolve()
                arc_name = bundled_files.get(src)
                if arc_name is None:
                    arc_name = _unique_arc(folder, src.name)
                    zf.write(src, arc_name)
                    bundled_files[src] = arc_name
                bundled_assets[key] = arc_name

        bundled_audio_tracks: Dict[int, dict] = {}
        for idx, trk in enumerate(proj_copy.get("audio_tracks") or []):
            if not isinstance(trk, dict):
                continue
            trk_entry: dict = {}
            for t_key in ("file_path", "wav_path"):
                val = trk.get(t_key)
                if val and Path(val).is_file():
                    src = Path(val).resolve()
                    arc_name = bundled_files.get(src)
                    if arc_name is None:
                        arc_name = _unique_arc("tracks", src.name)
                        zf.write(src, arc_name)
                        bundled_files[src] = arc_name
                    trk_entry[t_key] = arc_name
            if trk_entry:
                bundled_audio_tracks[idx] = trk_entry

        for ef in extra_files or []:
            ep = Path(ef)
            if ep.is_file():
                arc_name = _unique_arc("fonts", ep.name)
                zf.write(ep, arc_name)
                bundled_extras.append(arc_name)

        if karaoke_pybridge is not None or (db_path and Path(db_path).is_file()):
            with tempfile.TemporaryDirectory() as tmp_d:
                snap = Path(tmp_d) / "project.kproj"
                if db_path and Path(db_path).is_file():
                    _snapshot_sqlite_db(Path(db_path), snap)
                if karaoke_pybridge is not None:
                    snapshot_db = karaoke_pybridge.PyProjectDatabase(str(snap))
                    snapshot_db.save_project(json.dumps(proj_copy), "export_kpack_snapshot", False)
                    del snapshot_db  # Close/checkpoint the WAL before adding the standalone DB.
                zf.write(snap, "project.kproj")

        manifest = {
            "format_version": "1.0.0",
            "title": proj_copy.get("title", "Untitled"),
            "artist": proj_copy.get("artist", "Unknown"),
            "bundled_assets": bundled_assets,
            "bundled_audio_tracks": {str(k): v for k, v in bundled_audio_tracks.items()},
            "extra_files": bundled_extras,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        zf.writestr("project.json", json.dumps(proj_copy, ensure_ascii=False, indent=2))
        zf.writestr(
            "style.kstyle.json",
            json.dumps(
                {"schema": "karaoke_studio_style_template/1.0", "preset": proj_copy["style_preset"]},
                ensure_ascii=False,
                indent=2,
            ),
        )

    return out_path


def import_kpack(kpack_path: str | Path, extract_dir: str | Path) -> dict:
    """
    Extracts a `.kpack` archive safely into `extract_dir`, relinks media asset paths,
    initializes `extract_dir/project.kproj` WAL database, and returns the relinked project dict.
    """
    src_zip = Path(kpack_path)
    target_root = Path(extract_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src_zip, "r") as zf:
        for member in zf.infolist():
            dest = (target_root / member.filename).resolve()
            if dest != target_root and target_root not in dest.parents:
                raise ValueError(f"Unsafe archive entry path: {member.filename}")
        zf.extractall(target_root)

    manifest = json.loads((target_root / "manifest.json").read_text(encoding="utf-8"))
    proj = json.loads((target_root / "project.json").read_text(encoding="utf-8"))
    proj["style_preset"] = normalize_style_preset(proj.get("style_preset") or {})

    bundled_assets = manifest.get("bundled_assets") or {}
    for key, _folder in MEDIA_ASSET_KEYS:
        arc = bundled_assets.get(key)
        if arc:
            extracted_file = (target_root / arc).resolve()
            if target_root not in extracted_file.parents:
                raise ValueError(f"Unsafe bundled asset path: {arc}")
            if extracted_file.is_file():
                proj[key] = str(extracted_file)

    bundled_tracks = manifest.get("bundled_audio_tracks") or {}
    audio_tracks = proj.get("audio_tracks") or []
    for idx_s, trk_map in bundled_tracks.items():
        try:
            idx = int(idx_s)
        except ValueError:
            continue
        if not (0 <= idx < len(audio_tracks)) or not isinstance(trk_map, dict):
            continue
        for t_key in ("file_path", "wav_path"):
            arc = trk_map.get(t_key)
            if arc:
                extracted_file = (target_root / arc).resolve()
                if target_root not in extracted_file.parents:
                    raise ValueError(f"Unsafe bundled track path: {arc}")
                if extracted_file.is_file():
                    audio_tracks[idx][t_key] = str(extracted_file)

    kproj_path = target_root / "project.kproj"
    if karaoke_pybridge is not None:
        db = karaoke_pybridge.PyProjectDatabase(str(kproj_path))
        # Imported history contains paths from the originating machine. Start a fresh
        # baseline so Undo cannot resurrect those stale references after relinking.
        conn = sqlite3.connect(str(kproj_path))
        try:
            with conn:
                conn.execute("DELETE FROM undo_redo_log")
                conn.execute("DELETE FROM app_state WHERE key = 'undo_cursor'")
        finally:
            conn.close()
        db.save_project(json.dumps(proj), "import_kpack", True)

    return proj
