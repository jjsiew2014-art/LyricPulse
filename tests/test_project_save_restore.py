"""Persistence regressions; window callbacks use stand-ins, never a QApplication."""
from __future__ import annotations

import copy
import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import karaoke_pybridge
from app.project_pack import export_kpack, import_kpack
from app.ui import main_window


def sample_project() -> dict:
    project = json.loads(karaoke_pybridge.default_project_json())
    project["title"] = "保存恢复测试"
    project["artist"] = "Test"
    project["lines"] = [{
        "line_id": "L001", "role": "default", "layout_slot": "auto",
        "start_ms": 1000, "end_ms": 2000, "pre_roll_ms": 0, "post_roll_ms": 0,
        "countdown_dots": False, "translation_text": None,
        "tokens": [{
            "token_id": "T001", "text": "测试", "ruby": None, "lang": "zh",
            "start_ms": 1000, "end_ms": 2000, "confidence": 0.75,
            "status": "verified", "review_reason": None, "sub_curves": [],
        }],
    }]
    return project


class TextField:
    def __init__(self, value: str = ""):
        self.value = value
        self.blocked = False

    def text(self):
        return self.value

    def setText(self, value):
        self.value = value

    def blockSignals(self, blocked):
        old, self.blocked = self.blocked, blocked
        return old

    def clear(self):
        self.value = ""

    def setPlainText(self, value):
        self.value = value


class SessionHarness:
    """Execute production callbacks with the real database and no native widgets."""
    _sync_line_style_overrides = main_window.KaraokeStudioWindow._sync_line_style_overrides
    _sync_project_metadata_for_save = main_window.KaraokeStudioWindow._sync_project_metadata_for_save
    _restore_project_metadata_controls = main_window.KaraokeStudioWindow._restore_project_metadata_controls
    _apply_style_to_selected_line = main_window.KaraokeStudioWindow._apply_style_to_selected_line
    _apply_style_globally = main_window.KaraokeStudioWindow._apply_style_globally
    _persist_project = main_window.KaraokeStudioWindow._persist_project
    _save_project_quick = main_window.KaraokeStudioWindow._save_project_quick
    _save_project_dialog = main_window.KaraokeStudioWindow._save_project_dialog
    _undo = main_window.KaraokeStudioWindow._undo
    _redo = main_window.KaraokeStudioWindow._redo
    _init_default_project = main_window.KaraokeStudioWindow._init_default_project
    open_project_file = main_window.KaraokeStudioWindow.open_project_file
    _resolve_reopened_media_path = staticmethod(main_window.KaraokeStudioWindow._resolve_reopened_media_path)

    def __init__(self, db_path: Path):
        self.project = sample_project()
        self.db = karaoke_pybridge.PyProjectDatabase(str(db_path))
        self.db.save_project(json.dumps(self.project), "baseline", True)
        self.project_db_path = str(db_path)
        self._is_dirty = False
        self.ui_lang = "zh"
        self._audio_path = ""
        self._bg_media_path = ""
        self._inst_override_path = ""
        self._line_style_overrides = {}
        self._playback_rate = 1.0
        self.ed_title = TextField(self.project["title"])
        self.ed_artist = TextField(self.project["artist"])
        self.ed_bg_media = TextField()
        self.ed_inst_audio = TextField()
        self.lbl_audio_path = TextField()
        self.txt_lyrics = TextField()
        self.timeline_widget = MagicMock(selected_line_id="L001")
        self.preview_widget = MagicMock()
        self.btn_play = MagicMock()
        self._sim_timer = MagicMock()
        self._media_player = MagicMock()
        self._bg_video_player = MagicMock()
        self._safe_stop_player = MagicMock()
        self._reset_media_track_enables = MagicMock()
        self._load_project_audio_tracks = MagicMock()
        self._apply_playback_speed = MagicMock()
        self._update_media_status_banner = MagicMock()
        self._update_project_badge = MagicMock()
        self._sync_style_controls_from_project = MagicMock()
        self._default_dialog_path = lambda name="": name
        self._remember_open_dir = MagicMock()
        self._match_export_quality_to_video = MagicMock()
        self._is_text_input_widget = lambda _widget: False
        self._status = MagicMock()

    def statusBar(self):
        return self._status

    def _refresh_views(self):
        self._sync_line_style_overrides()
        self.preview_styles = copy.deepcopy(self._line_style_overrides)

    def _on_style_edited(self):
        self._persist_project("edit_style")
        self._refresh_views()


@pytest.mark.parametrize("source", [r"C:\素材\原始视频.mov", "/Users/editor/素材/原始视频.mov"])
def test_file_roundtrip_preserves_original_media_and_partial_line_styles(tmp_path, source):
    project = sample_project()
    project["source_media_path"] = source
    project["line_style_overrides"] = {
        "L001": {"font_size": 96, "position": {"upper_x": -50.0}, "future_key": {"enabled": True}},
    }
    path = tmp_path / "工程.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(path))
    db.save_project(json.dumps(project), "save", True)
    del db
    reopened = karaoke_pybridge.PyProjectDatabase(str(path))
    loaded = json.loads(reopened.load_project())
    assert loaded["source_media_path"] == source
    assert loaded["line_style_overrides"] == project["line_style_overrides"]
    assert loaded["lines"] == project["lines"]
    assert loaded["audio_path"] == project["audio_path"]


def test_saved_state_recovers_after_process_exit_with_uncheckpointed_wal(tmp_path):
    project = sample_project()
    project["source_media_path"] = "original.mov"
    project["line_style_overrides"] = {"L001": {"font_size": 92}}
    path = tmp_path / "crash.kproj"
    child_code = (
        "import json,os,sys,karaoke_pybridge; "
        "db=karaoke_pybridge.PyProjectDatabase(sys.argv[1]); "
        "db.save_project(sys.stdin.read(),'saved_before_exit',True); "
        "os._exit(0)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", child_code, str(path)],
        input=json.dumps(project), text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert Path(f"{path}-wal").is_file()
    db = karaoke_pybridge.PyProjectDatabase(str(path))
    recovered = json.loads(db.load_project())
    assert recovered["source_media_path"] == project["source_media_path"]
    assert recovered["line_style_overrides"] == project["line_style_overrides"]
    assert recovered["lines"] == project["lines"]


def test_legacy_schema_and_undo_snapshots_are_migrated_idempotently(tmp_path):
    path = tmp_path / "legacy.kproj"
    baseline = sample_project()
    edited = copy.deepcopy(baseline)
    edited["title"] = "第二个版本"
    db = karaoke_pybridge.PyProjectDatabase(str(path))
    db.save_project(json.dumps(baseline), "baseline", True)
    db.save_project(json.dumps(edited), "edit", True)
    del db
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE project_meta DROP COLUMN source_media_path")
        conn.execute("ALTER TABLE project_meta DROP COLUMN line_style_overrides_json")
        for seq, payload in conn.execute("SELECT seq, snapshot_json FROM undo_redo_log").fetchall():
            legacy = json.loads(payload)
            legacy.pop("source_media_path", None)
            legacy.pop("line_style_overrides", None)
            conn.execute("UPDATE undo_redo_log SET snapshot_json=? WHERE seq=?", (json.dumps(legacy), seq))
    for _ in range(2):
        db = karaoke_pybridge.PyProjectDatabase(str(path))
        loaded = json.loads(db.load_project())
        assert loaded["title"] == edited["title"]
        assert loaded["lines"] == baseline["lines"]
        assert loaded["source_media_path"] is None
        assert loaded["line_style_overrides"] == {}
        del db
    db = karaoke_pybridge.PyProjectDatabase(str(path))
    assert json.loads(db.undo())["title"] == baseline["title"]
    assert json.loads(db.redo())["title"] == edited["title"]
    with sqlite3.connect(path) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(project_meta)")]
        assert columns.count("source_media_path") == 1
        assert columns.count("line_style_overrides_json") == 1


def test_line_style_apply_marks_dirty_and_survives_undo_redo_and_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(main_window, "QApplication", SimpleNamespace(focusWidget=lambda: None))
    session = SessionHarness(tmp_path / "session.kproj")
    session._audio_path = r"C:\素材\原始视频.mov"
    assert session._apply_style_to_selected_line()
    assert session._is_dirty
    captured = copy.deepcopy(session.project["line_style_overrides"]["L001"])
    session.project["style_preset"]["indicator"]["size"] = 77
    assert session.project["line_style_overrides"]["L001"] == captured
    session._undo()
    assert session.project["line_style_overrides"] == {}
    assert session.preview_styles == {}
    session._redo()
    assert session.project["line_style_overrides"]["L001"] == captured
    assert session.preview_styles["L001"] == captured
    assert session.project["source_media_path"] == session._audio_path
    assert session._save_project_quick()
    assert not session._is_dirty
    reopened = SessionHarness(tmp_path / "other.kproj")
    reopened.open_project_file(session.project_db_path)
    assert reopened.preview_styles["L001"] == captured
    assert reopened._audio_path == r"C:\素材\原始视频.mov"


def test_project_switch_and_new_project_do_not_inherit_line_styles(tmp_path):
    first = SessionHarness(tmp_path / "first.kproj")
    first._apply_style_to_selected_line()
    second = SessionHarness(tmp_path / "second.kproj")
    first.open_project_file(second.project_db_path)
    assert first.project["line_style_overrides"] == {}
    assert first.preview_styles == {}
    first._init_default_project()
    first._refresh_views()
    assert first._line_style_overrides == {}


def test_global_style_clear_is_saved_and_undoable(tmp_path, monkeypatch):
    monkeypatch.setattr(main_window, "QApplication", SimpleNamespace(focusWidget=lambda: None))
    session = SessionHarness(tmp_path / "global.kproj")
    session._apply_style_to_selected_line()
    captured = copy.deepcopy(session.project["line_style_overrides"])
    session._apply_style_globally()
    assert session.project["line_style_overrides"] == {}
    assert json.loads(session.db.load_project())["line_style_overrides"] == {}
    session._undo()
    assert session.preview_styles == captured


def test_removed_lines_do_not_leave_overrides_for_reused_ids(tmp_path):
    session = SessionHarness(tmp_path / "removed.kproj")
    session._apply_style_to_selected_line()
    session.project["lines"] = []
    session._persist_project("remove_line")
    assert session.project["line_style_overrides"] == {}
    assert json.loads(session.db.load_project())["line_style_overrides"] == {}


def test_metadata_undo_restores_controls_before_next_save(tmp_path, monkeypatch):
    monkeypatch.setattr(main_window, "QApplication", SimpleNamespace(focusWidget=lambda: None))
    session = SessionHarness(tmp_path / "metadata.kproj")
    session.ed_title.setText("更改的名称")
    session.ed_bg_media.setText("background.mov")
    session.ed_inst_audio.setText("instrumental.wav")
    session._audio_path = "original.mov"
    session._persist_project("edit_metadata")
    session._undo()
    assert session.ed_title.text() == "保存恢复测试"
    assert session.ed_bg_media.text() == ""
    assert session.ed_inst_audio.text() == ""
    assert session._audio_path == ""
    assert session._save_project_quick()
    loaded = json.loads(session.db.load_project())
    assert loaded["title"] == "保存恢复测试"
    assert loaded["source_media_path"] is None
    assert loaded["background_media_path"] is None
    assert loaded["instrumental_audio_path"] is None


def test_clearing_media_controls_removes_old_references(tmp_path):
    session = SessionHarness(tmp_path / "clear.kproj")
    session.ed_bg_media.setText("background.mov")
    session.ed_inst_audio.setText("instrumental.wav")
    session._persist_project("add_media")
    session.ed_bg_media.clear()
    session.ed_inst_audio.clear()
    session._persist_project("remove_media")
    loaded = json.loads(session.db.load_project())
    assert loaded["background_media_path"] is None
    assert loaded["instrumental_audio_path"] is None


@pytest.mark.parametrize("kind", ["missing", "corrupt"])
def test_failed_open_keeps_current_project_and_playback(tmp_path, kind):
    session = SessionHarness(tmp_path / "current.kproj")
    old_db, old_project, old_path = session.db, session.project, session.project_db_path
    candidate = tmp_path / f"{kind}.kproj"
    if kind == "corrupt":
        candidate.write_bytes(b"not a SQLite database")
    with pytest.raises(Exception):
        session.open_project_file(str(candidate))
    assert session.db is old_db
    assert session.project is old_project
    assert session.project_db_path == old_path
    session._sim_timer.stop.assert_not_called()
    if kind == "missing":
        assert not candidate.exists()


def test_failed_save_as_keeps_current_database(tmp_path, monkeypatch):
    session = SessionHarness(tmp_path / "current.kproj")
    session._is_dirty = True
    old_db, old_path = session.db, session.project_db_path
    target = tmp_path / "target.kproj"
    monkeypatch.setattr(main_window, "QFileDialog", SimpleNamespace(getSaveFileName=lambda *_: (str(target), "")))
    failing_db = MagicMock()
    failing_db.save_project.side_effect = OSError("simulated disk full")
    monkeypatch.setattr(main_window, "karaoke_pybridge", SimpleNamespace(PyProjectDatabase=lambda _: failing_db))
    with pytest.raises(OSError):
        session._save_project_dialog()
    assert session.db is old_db
    assert session.project_db_path == old_path
    assert session._is_dirty


@pytest.mark.parametrize("reference", ["media/clip.mov", r"media\clip.mov", r"Z:\previous\clip.mov", "/previous/clip.mov"])
def test_media_relink_relative_and_cross_platform_paths(tmp_path, reference):
    nested = tmp_path / "media"
    nested.mkdir()
    (nested / "clip.mov").write_bytes(b"nested media")
    (tmp_path / "clip.mov").write_bytes(b"root media")
    result = SessionHarness._resolve_reopened_media_path(reference, tmp_path)
    expected = nested / "clip.mov" if reference.startswith("media") else tmp_path / "clip.mov"
    assert Path(result) == expected
    assert SessionHarness._resolve_reopened_media_path(str(nested), tmp_path) is None


def test_reopen_keeps_missing_original_reference_when_decoded_audio_exists(tmp_path):
    session = SessionHarness(tmp_path / "source.kproj")
    wav = tmp_path / "decoded.wav"
    wav.write_bytes(b"test audio; mocked loading")
    project = sample_project()
    project["audio_path"] = str(wav)
    project["source_media_path"] = r"Z:\missing\original.mov"
    session.db.save_project(json.dumps(project), "source", True)
    session.open_project_file(session.project_db_path)
    assert session._audio_path == project["source_media_path"]
    assert session._save_project_quick()
    assert json.loads(session.db.load_project())["source_media_path"] == project["source_media_path"]


def test_kpack_preserves_source_styles_and_current_snapshot_without_mutating_original_db(tmp_path):
    project = sample_project()
    wav, original = tmp_path / "decoded.wav", tmp_path / "original.mov"
    wav.write_bytes(b"decoded test audio")
    original.write_bytes(b"original test video")
    project.update(audio_path=str(wav), source_media_path=str(original), background_media_path=str(original))
    path = tmp_path / "source.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(path))
    db.save_project(json.dumps(project), "initial", True)
    project["title"] = "尚未单独保存的最新工程"
    project["line_style_overrides"] = {"L001": {"font_size": 92, "future_key": {"value": 1}}}
    archive = export_kpack(project, tmp_path / "project.kpack", db_path=path)
    with zipfile.ZipFile(archive) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["bundled_assets"]["source_media_path"] == manifest["bundled_assets"]["background_media_path"]
        assert len([p for p in zf.namelist() if p.endswith("original.mov")]) == 1
        zf.extract("project.kproj", tmp_path / "snapshot")
    snap_db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "snapshot/project.kproj"))
    assert json.loads(snap_db.load_project())["line_style_overrides"] == project["line_style_overrides"]
    assert json.loads(db.load_project())["title"] != project["title"]
    restored = import_kpack(archive, tmp_path / "restored")
    assert restored["line_style_overrides"] == project["line_style_overrides"]
    assert Path(restored["source_media_path"]).read_bytes() == original.read_bytes()
    assert Path(restored["audio_path"]).read_bytes() == wav.read_bytes()
    restored_db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "restored/project.kproj"))
    assert not restored_db.can_undo()
    assert json.loads(restored_db.load_project())["source_media_path"] == restored["source_media_path"]
    edited = copy.deepcopy(restored)
    edited["title"] = "再次编辑"
    restored_db.save_project(json.dumps(edited), "edit", True)
    undone = json.loads(restored_db.undo())
    assert undone["source_media_path"] == restored["source_media_path"]
    assert undone["line_style_overrides"] == restored["line_style_overrides"]


def test_kpack_without_saved_database_includes_consistent_project_snapshot(tmp_path):
    project = sample_project()
    project["line_style_overrides"] = {"L001": {"font_size": 90}}
    archive = export_kpack(project, tmp_path / "unsaved.kpack")
    with zipfile.ZipFile(archive) as zf:
        assert "project.kproj" in zf.namelist()
    restored = import_kpack(archive, tmp_path / "imported")
    assert restored["line_style_overrides"] == project["line_style_overrides"]


@pytest.mark.parametrize(
    "origin_prefix",
    [r"C:\Studio\Original", "/Users/editor/Studio/Original"],
)
@pytest.mark.parametrize(
    "scenario",
    ["audio_only", "video", "separate_bg"],
)
def test_reopen_matrix_audio_video_separate_bg_relocated_and_cross_os(
    tmp_path, origin_prefix, scenario
):
    sep = "\\" if origin_prefix.startswith("C:") else "/"
    relocated = tmp_path / f"relocated_{scenario}_{'win' if sep == '\\' else 'mac'}"
    relocated.mkdir(parents=True)

    wav_name = "decoded_mix.wav"
    (relocated / wav_name).write_bytes(b"RIFF-decoded")

    if scenario == "audio_only":
        src_name = "master_song.mp3"
        bg_name = None
    elif scenario == "video":
        src_name = "music_video.mp4"
        bg_name = "music_video.mp4"
    else:
        src_name = "lossless_audio.flac"
        bg_name = "stage_loop.mov"

    (relocated / src_name).write_bytes(b"source-bytes")
    if bg_name and bg_name != src_name:
        (relocated / bg_name).write_bytes(b"bg-bytes")

    kproj_path = relocated / "song.kproj"
    proj = sample_project()
    proj["audio_path"] = f"{origin_prefix}{sep}{wav_name}"
    proj["source_media_path"] = f"{origin_prefix}{sep}{src_name}"
    proj["background_media_path"] = f"{origin_prefix}{sep}{bg_name}" if bg_name else None

    db = karaoke_pybridge.PyProjectDatabase(str(kproj_path))
    db.save_project(json.dumps(proj), "cross_os_save", True)
    del db

    session = SessionHarness(tmp_path / f"host_{scenario}_{'win' if sep == '\\' else 'mac'}.kproj")
    session.open_project_file(str(kproj_path))

    assert Path(session.project["audio_path"]) == (relocated / wav_name)
    assert Path(session.project["source_media_path"]) == (relocated / src_name)
    assert session._audio_path == str(relocated / src_name)
    if bg_name:
        assert Path(session.project["background_media_path"]) == (relocated / bg_name)
    else:
        assert session.project["background_media_path"] is None

    session._load_project_audio_tracks.assert_called_once()
    call_args, call_kwargs = session._load_project_audio_tracks.call_args
    assert Path(call_args[0]) == (relocated / wav_name)
    assert call_kwargs["probe_video"] is False
    # Re-saving keeps the distinct source_media_path, audio_path & background_media_path intact
    assert session._save_project_quick()
    reloaded = json.loads(session.db.load_project())
    assert Path(reloaded["source_media_path"]) == (relocated / src_name)
    assert Path(reloaded["audio_path"]) == (relocated / wav_name)
