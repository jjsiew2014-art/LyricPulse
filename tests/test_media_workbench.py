from __future__ import annotations

import copy
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QTextCursor
from PySide6.QtWidgets import QApplication

from app.ui.main_window import KaraokeStudioWindow
from app.ui.media_workbench import MediaDropButton, clean_raw_lyrics, replace_line_part, _SeparationPipeline
from app.subtitle_tracks import create_subtitle_track, ensure_subtitle_tracks, get_active_subtitle_track


@pytest.fixture(scope='module')
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt_app, monkeypatch):
    # No actual media players, inference, persistence or dialogs in presentation tests.
    win = KaraokeStudioWindow()
    monkeypatch.setattr(win, '_persist_project', lambda *_a, **_kw: None)
    monkeypatch.setattr(win, '_sync_project_to_db_quietly', lambda: None)
    win.ui_lang = 'zh'
    win._mw_retranslate()
    yield win
    win._is_dirty = False
    win.close()
    qt_app.processEvents()


def media_ready(win, tmp_path):
    media = tmp_path / 'A Song.wav'
    media.write_bytes(b'RIFF')
    win._audio_path = str(media)
    win.lbl_audio_path.setText(str(media))
    win.project['source_media_path'] = str(media)
    win._update_media_status_banner()
    return media


def test_cleaning_retains_parts_words_and_manual_splits():
    text = '\n [00:12.34][01:12.345] [男]  Hello/world  \r\n\n [女] 你好 \n'
    assert clean_raw_lyrics(text) == '[男]  Hello/world\n[女] 你好'


@pytest.mark.parametrize('text,pos,tag,expected', [
    ('hello\nworld', 8, '[女]', 'hello\n[女]world'),
    ('[男]hello', 6, '[合]', '[合]hello'),
    (' [男] [女] hello', 9, '[合]', '[合]hello'),
    ('', 0, '[男]', '[男]'),
])
def test_part_replaces_only_current_line(text, pos, tag, expected):
    result, cursor = replace_line_part(text, pos, tag)
    assert result == expected
    assert 0 <= cursor <= len(result)


def test_empty_state_and_removed_redundancy(window):
    assert window.btn_ai_align.text() == '请先导入音视频素材'
    assert not window.btn_ai_align.isEnabled()
    assert window.primary_asset_card.isHidden()
    assert not window.metadata_toggle.isChecked()
    assert window.metadata_body.isHidden()
    for name in ('btn_choose_media', 'btn_import_video_side', 'btn_import_txt', 'btn_import_srt'):
        assert getattr(window, name).isHidden()
    assert '用 /' not in window.txt_lyrics.placeholderText()
    assert window._media_header_bar.height() == 34
    assert window.raw_track_toolbar.height() == 32
    assert window.raw_microbar.height() == 28


def test_three_footer_states_and_busy_lock(window, tmp_path):
    media_ready(window, tmp_path)
    assert window.btn_ai_align.text() == 'AI 语音转写生成歌词'
    assert window.btn_load_lyrics_to_sheet.isHidden()
    window.txt_lyrics.setPlainText('[男]你好\n[女]世界')
    assert window.btn_ai_align.text() == '载入并全曲对齐'
    assert not window.btn_load_lyrics_to_sheet.isHidden()
    assert '2 行 · 4 字' in window.raw_lyrics_stats.text()
    window._set_ai_buttons_enabled(False)
    assert not window.btn_ai_align.isEnabled()
    assert not window.btn_load_lyrics_to_sheet.isEnabled()
    assert not window.btn_separate_stems.isEnabled()
    window._set_ai_buttons_enabled(True)
    assert window.btn_ai_align.isEnabled()


def test_primary_routes_to_load_then_full_song_only(window, tmp_path, monkeypatch):
    media_ready(window, tmp_path)
    window.txt_lyrics.setPlainText('sample words')
    calls = []
    monkeypatch.setattr(window, '_mw_load_only', lambda: calls.append('load') or True)
    monkeypatch.setattr(window, '_run_ai_align', lambda **kwargs: calls.append(kwargs))
    window._mw_primary_action()
    assert calls == ['load', {'wait': False, 'force_full_song': True}]
    calls.clear()
    monkeypatch.setattr(window, '_mw_load_only', lambda: False)
    window._mw_primary_action()
    assert calls == []
    window.txt_lyrics.clear()
    monkeypatch.setattr(window, '_run_ai_asr', lambda **kwargs: calls.append(kwargs))
    window._mw_primary_action()
    assert calls == [{'confirm_protect': True, 'wait': False}]


def test_cleaning_and_part_insertion_are_undoable(window):
    window.txt_lyrics.setPlainText('first\n[男]second')
    cursor = window.txt_lyrics.textCursor()
    cursor.setPosition(len('first\n[男]se'))
    window.txt_lyrics.setTextCursor(cursor)
    window._mw_insert_part('[女]')
    assert window.txt_lyrics.toPlainText() == 'first\n[女]second'
    window.txt_lyrics.undo()
    assert window.txt_lyrics.toPlainText() == 'first\n[男]second'
    window.txt_lyrics.setPlainText('[00:12.34] line\n\nnext')
    window._mw_clean_lyrics()
    assert window.txt_lyrics.toPlainText() == 'line\nnext'
    window.txt_lyrics.undo()
    assert window.txt_lyrics.toPlainText() == '[00:12.34] line\n\nnext'


def test_lyrics_drop_reuses_multi_file_import(window, tmp_path, monkeypatch):
    paths = [str(tmp_path / 'verse.txt'), str(tmp_path / 'chorus.lrc'), str(tmp_path / 'timed.srt')]
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(path) for path in paths])
    handler = Mock()
    monkeypatch.setattr(window, 'import_subtitle_files', handler)
    event = QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.txt_lyrics.dropEvent(event)
    assert event.isAccepted()
    # QUrl normalizes Windows separators; the file identity and ordering must be
    # preserved, not the original slash spelling.
    handler.assert_called_once_with([url.toLocalFile() for url in mime.urls()], show_dialog=False)


def test_primary_drop_reuses_existing_media_import(window, tmp_path, monkeypatch):
    path = str(tmp_path / 'song.mp3')
    handler = Mock()
    monkeypatch.setattr(window, 'import_media_file', handler)
    window.primary_dropzone.filesDropped.emit([path])
    handler.assert_called_once_with(path, background=True)


def test_metadata_summary_and_localization(window):
    window.ed_title.setText('Example Song')
    window.lang_combo.setCurrentIndex(2)
    assert 'Example Song' in window.metadata_summary.toolTip()
    assert '粤' in window.metadata_summary.toolTip()
    window.metadata_toggle.setChecked(True)
    assert not window.metadata_body.isHidden()
    for language in ('en', 'zh-TW', 'zh'):
        window.ui_lang = language
        window._retranslate_ui()
        assert not window.meta_box.title()
        assert not window.lyr_box.title()
        for label in (window.lbl_song_title, window.lbl_artist, window.lbl_lang_hint):
            assert not label.text().endswith((':', '：'))
    window.metadata_toggle.setChecked(False)
    assert window.metadata_body.isHidden()


def test_stem_clear_never_deletes_files_or_unrelated_tracks(window, tmp_path, monkeypatch):
    path = str(tmp_path / 'instrumental.wav')
    Path(path).write_bytes(b'RIFF')
    window.project['instrumental_audio_path'] = path
    window.ed_inst_audio.setText(path)
    original = {'track_id': 'A1', 'role': 'master', 'file_path': 'original.wav'}
    unrelated = {'track_id': 'A3', 'role': 'extra', 'file_path': 'other.wav'}
    designated = {'track_id': 'A2', 'role': 'minus_one', 'file_path': path}
    window.project['audio_tracks'] = [original, designated, unrelated]
    monkeypatch.setattr(window, '_sync_audio_tracks_to_timeline_and_mixer', lambda: None)
    monkeypatch.setattr(window, '_refresh_audio_track_controls', lambda: None)
    window._mw_clear_stem('inst')
    assert Path(path).exists()
    assert window.project['audio_tracks'] == [original, unrelated]
    assert window.project['instrumental_audio_path'] is None
    assert window.ed_inst_audio.text() == ''


def test_stem_adapter_uses_existing_separator_not_alignment_or_asr(tmp_path):
    separator = Mock()
    separator.separate.return_value = SimpleNamespace(vocal_stem_path='vocal.wav', instrumental_stem_path='inst.wav')
    pipeline = SimpleNamespace(separator=separator, aligner=Mock(), asr=Mock())
    progress = Mock()
    cancelled = lambda: False
    log = Mock()
    result = _SeparationPipeline(pipeline).process_song('input.wav', str(tmp_path), progress, cancelled, log)
    assert result == {'vocal_stem_path': 'vocal.wav', 'instrumental_audio_path': 'inst.wav'}
    separator.unload_model.assert_called_once()
    assert not pipeline.aligner.mock_calls
    assert not pipeline.asr.mock_calls


def test_load_snapshot_is_isolated_per_track_and_project(window):
    ensure_subtitle_tracks(window.project)
    window.txt_lyrics.setPlainText('raw first track')
    first_key = window._mw_track_key()
    window._mw_loaded_raw[first_key] = window.txt_lyrics.toPlainText()
    window._mw_update_state()
    assert '已同步' in window.raw_lyrics_stats.text()
    second = create_subtitle_track(window.project, name='Second', lines=[], current_raw_lyrics=window.txt_lyrics.toPlainText())
    window.switch_subtitle_track(second['track_id'])
    assert window._mw_track_key() != first_key
    window.txt_lyrics.setPlainText('raw second track')
    assert '未载入' in window.raw_lyrics_stats.text()
    window.project = copy.deepcopy(window.project)
    assert window._mw_track_key()[0] != first_key[0]


@pytest.mark.parametrize('width', [235, 900])
@pytest.mark.parametrize('active', [False, True])
def test_dropzone_border_covers_all_four_edges(window, width, active):
    # Isolate the real component from the hidden main-window layout: grab() can
    # activate that layout and undo a manually requested size before rasterization.
    button = MediaDropButton()
    button.setObjectName(window.primary_dropzone.objectName())
    button.setStyleSheet(window.primary_dropzone.styleSheet() or window.styleSheet())
    button.setEnabled(True)
    button._drop_hover = active
    button.resize(width, 120)
    image = button.grab().toImage()
    scale = image.devicePixelRatio()
    assert image.width() / scale == width and image.height() / scale == 120
    background = image.pixelColor(image.width() // 2, image.height() // 2)
    assert max(background.red(), background.green(), background.blue()) < 64

    def has_outline(x, y):
        color = image.pixelColor(int(x * scale), int(y * scale))
        # Detect contrast against the actual NLE background, which may be L1 or
        # L2. An absolute brightness threshold would count the L2 fill as a border.
        return max(abs(color.red() - background.red()),
                   abs(color.green() - background.green()),
                   abs(color.blue() - background.blue())) > 8

    # Test whole strips rather than individual pixels: a dashed outline intentionally has gaps.
    top = sum(any(has_outline(x, y) for y in (1, 2)) for x in range(10, width - 10))
    bottom = sum(any(has_outline(x, y) for y in (118, 119)) for x in range(10, width - 10))
    left = sum(any(has_outline(x, y) for x in (1, 2)) for y in range(10, 110))
    right = sum(any(has_outline(x, y) for x in (width - 2, width - 1)) for y in range(10, 110))
    assert top > 10 and bottom > 10 and left > 5 and right > 5
