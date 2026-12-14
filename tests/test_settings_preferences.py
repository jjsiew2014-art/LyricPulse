from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QFrame, QLabel, QWidget, QToolButton, QPushButton

from ai_worker.hardware_probe import make_placeholder_hardware
from ai_worker.model_manager import ModelManager
from app import preferences
from app.preferences_runtime import handle_preference_shortcut, qsv_export_arguments, clear_generated_cache
from app.ui import settings_dialog, model_manager_dialog, dialogs, theme, project_settings_dialog
from app.ui.settings_dialog import SettingsDialog


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    for module in (preferences, theme, dialogs, project_settings_dialog):
        monkeypatch.setattr(module, "_theme_settings_file_path", lambda *args: path)
    path.write_text(json.dumps({"ui_theme": "blue", "models_dir": "keep-models", "future_field": {"value": 42}, "preferences": {"cache_dir": str(tmp_path / "_studio_cache")}}), encoding="utf-8")
    return path


class Window(QWidget):
    def __init__(self, manager):
        super().__init__()
        self.ui_lang, self.ui_theme = "zh", "blue"
        self.ai_pipeline = SimpleNamespace(model_manager=manager)
        for key in ("vocal_sep", "tail_ext", "checker", "beat_grid", "snap_beat", "auto_loop"):
            widget = QCheckBox(self)
            widget.setChecked(True)
            setattr(self, "chk_" + key, widget)
        self.tap_mode_combo = QComboBox(self)
        self.tap_mode_combo.addItem("Hold", "hold_release")
        self.tap_mode_combo.addItem("Beat", "rhythmic_beat")
        self.project = {"instrumental_audio_path": "preserve.wav"}
        self._is_playing = False
        self.autosave_applied = 0
        self.timeline_widget = SimpleNamespace()

    def set_theme(self, value):
        self.ui_theme = value
        theme.apply_theme_tokens(value)

    def set_language(self, value):
        self.ui_lang = value

    def _apply_autosave_settings(self):
        self.autosave_applied += 1

    def _open_console_log_dialog(self):
        self.console_opened = True


@pytest.fixture
def settings(app, isolated_config, tmp_path, monkeypatch):
    hw = make_placeholder_hardware("CPU")
    monkeypatch.setattr(settings_dialog, "get_cached_hardware", lambda: hw)
    monkeypatch.setattr(model_manager_dialog, "get_cached_runtime_probe", lambda *_: {"onnxruntime_available": True, "onnxruntime_version": "test", "ctranslate2_available": False, "mlx_available": False})
    window = Window(ModelManager(models_dir=tmp_path / "models"))
    dialog = SettingsDialog(window)
    yield dialog, window
    dialog.model_manager_widget.shutdown_worker()
    dialog.deleteLater()
    window.deleteLater()
    theme.apply_theme_tokens("blue")
    app.processEvents()


@pytest.mark.parametrize("initial_page", ["general", "ai_models", "shortcuts", "about"])
def test_settings_open_shows_only_the_finished_dialog(app, isolated_config, tmp_path, monkeypatch, initial_page):
    hw = make_placeholder_hardware("CPU")
    monkeypatch.setattr(settings_dialog, "get_cached_hardware", lambda: hw)
    monkeypatch.setattr(model_manager_dialog, "get_cached_runtime_probe", lambda *_: {"onnxruntime_available": False})
    refreshes = []
    refresh_table = model_manager_dialog.AIModelManagerWidget._refresh_table

    def count_model_refresh(widget):
        refreshes.append(widget)
        return refresh_table(widget)

    monkeypatch.setattr(model_manager_dialog.AIModelManagerWidget, "_refresh_table", count_model_refresh)
    window = Window(ModelManager(models_dir=tmp_path / "models"))
    window.show()
    app.processEvents()
    shown = []

    class WindowShows(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
                shown.append((type(obj).__name__, obj.objectName()))
            return False

    recorder = WindowShows()
    app.installEventFilter(recorder)
    dialog = None
    try:
        dialog = SettingsDialog(window, initial_page=initial_page)
        assert shown == [], f"Settings construction exposed temporary windows: {shown}"
        dialog.show()
        app.processEvents()
        assert shown == [("SettingsDialog", dialog.objectName())]
        assert dialog.isVisible()
        assert refreshes == [dialog.model_manager_widget], "Opening settings must not rebuild the model table twice"
        # Every ordinary child must already belong to the final dialog, not a
        # detached top-level control waiting to be hidden by layout reparenting.
        for button in dialog.findChildren(QPushButton):
            assert not button.isWindow()
    finally:
        app.removeEventFilter(recorder)
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_schema_unknown_fields_defaults_and_atomic_merge(isolated_config):
    data = preferences.load_preferences()
    assert data["tap_latency_ms"] == 0
    assert data["max_undo_steps"] == 100
    preferences.save_preferences({"tap_latency_ms": 900, "sample_rate": 123})
    saved = json.loads(isolated_config.read_text(encoding="utf-8"))
    assert saved["models_dir"] == "keep-models"
    assert saved["future_field"] == {"value": 42}
    assert saved["preferences"]["tap_latency_ms"] == 200
    assert saved["preferences"]["sample_rate"] == 44100
    assert not list(isolated_config.parent.glob(".preferences-*.tmp"))


def test_malformed_config_is_never_overwritten(isolated_config):
    isolated_config.write_text("{broken", encoding="utf-8")
    assert preferences.load_preferences()["tap_latency_ms"] == 0
    with pytest.raises(ValueError):
        preferences.save_preferences({"tap_latency_ms": 10})
    assert isolated_config.read_text(encoding="utf-8") == "{broken"


def test_shell_density_and_live_apply(settings, app, isolated_config):
    dialog, window = settings
    # No native window needs to be displayed for these structural assertions.
    assert dialog.pages.count() == 6
    assert dialog.findChild(QFrame, "SettingsSidebar").width() == 188
    assert all(w.height() == 40 for w in dialog.findChildren(QFrame, "PreferencePageHeader"))
    assert dialog.findChild(QFrame, "PrefFooter").height() == 44
    assert dialog.combo_ui_theme.isHidden()
    assert dialog.chk_vocal_sep.size().width() == 32
    assert dialog.chk_vocal_sep.size().height() == 18
    dialog.chk_vocal_sep.setChecked(False)
    assert not window.chk_vocal_sep.isChecked()
    assert preferences.load_preferences()["vocal_separation"] is False
    dialog.pref_tap_latency_ms.setValue(75)
    assert window.preferences["tap_latency_ms"] == 75
    dialog.combo_autosave.setCurrentIndex(dialog.combo_autosave.findData(3))
    assert json.loads(isolated_config.read_text(encoding="utf-8"))["autosave_interval_min"] == 3
    assert window.autosave_applied > 0
    assert window.project["instrumental_audio_path"] == "preserve.wav"
    assert not hasattr(dialog, "btn_exp_kpack")
    assert not hasattr(dialog, "ed_inst_audio")
    for label in dialog.findChildren(QLabel, "PrefRowTitle"):
        assert not label.text().endswith((":", "："))


def test_theme_language_search_and_diagnostics(settings, app):
    dialog, window = settings
    dialog._on_swatch_clicked("crimson")
    assert window.ui_theme == "crimson"
    assert theme.StudioColors.ACCENT_PRIMARY in dialog.styleSheet()
    for lang in ("en", "zh-TW", "zh"):
        dialog.combo_ui_lang.setCurrentIndex(dialog.combo_ui_lang.findData(lang))
        assert window.ui_lang == lang
        assert dialog.shortcuts_widget.ui_lang == lang
        assert dialog.model_manager_widget.ui_lang == lang
    dialog.ed_sidebar_search.setText("延迟")
    assert dialog.pages.currentIndex() == 1
    assert dialog._nav_buttons["sync"].isEnabled()
    dialog.ed_sidebar_search.setText("缓存")
    assert dialog.pages.currentIndex() == 2
    dialog.ed_sidebar_search.clear()
    assert all(b.isEnabled() for b in dialog._nav_buttons.values())
    assert "MLX" not in dialog.model_manager_widget.runtime_label.text()
    dialog._copy_diagnostics()
    text = QApplication.clipboard().text()
    assert "Python" in text and "PySide6" in text and "ONNX" in text
    assert dialog.btn_copy_diagnostics.text() == "已复制"
    dialog.btn_open_console_log.click()
    assert window.console_opened


def test_model_overflow_keeps_original_handlers(settings, monkeypatch):
    dialog, window = settings
    manager = window.ai_pipeline.model_manager
    first = next(iter(manager.catalog))
    manager.provision_verified_local_weights(first)
    widget = dialog.model_manager_widget
    widget._refresh_table()
    assert widget.table.isColumnHidden(1)
    cell = widget.table.cellWidget(0, 5)
    button = cell.findChild(QToolButton)
    assert button is not None
    assert len(button.menu().actions()) == 3
    assert not cell.findChildren(QPushButton)
    calls = []
    monkeypatch.setattr(widget, "_start_download", lambda mid: calls.append(("download", mid)))
    monkeypatch.setattr(widget, "_import_offline", lambda mid: calls.append(("import", mid)))
    monkeypatch.setattr(widget, "_remove_model", lambda mid, confirm: calls.append(("remove", mid, confirm)))
    for action in button.menu().actions():
        action.trigger()
    assert calls == [("download", first), ("import", first), ("remove", first, True)]
    assert "onnx_protobuf" not in widget.table.item(0, 4).text()


def test_shortcut_capture_conflicts_filter_reset_and_live_dispatch(settings, monkeypatch):
    dialog, window = settings
    editor = dialog.shortcuts_widget
    assert editor.begin_capture("fit")
    assert not editor.commit_capture("V")
    assert editor._status_kind == "warn"
    assert editor.begin_capture("fit")
    assert editor.commit_capture("F7")
    assert window._preference_shortcuts["fit"] == "F7"
    calls = []
    window.tap_controller = SimpleNamespace(state=SimpleNamespace(active=False))
    window.timeline_widget = SimpleNamespace(zoom_to_fit=lambda: calls.append("fit"), split_selected_token=lambda: None, verify_selected_token=lambda: None)
    # Other callbacks are evaluated when dispatch is constructed.
    for name in ("_toggle_play", "_on_tap_press", "_on_tap_release", "_on_tap_rest_or_end", "_on_tap_step_back", "_new_project", "_undo", "_toggle_stage_fullscreen"):
        setattr(window, name, lambda: None)
    event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_F7, Qt.KeyboardModifier.NoModifier)
    assert handle_preference_shortcut(window, event) is True
    assert calls == ["fit"]
    editor.ed_search.setText("F7")
    row = editor._row_of("fit")
    assert not editor.table.isRowHidden(row)
    editor.reset_action("fit")
    assert "fit" not in window._preference_shortcuts
    assert editor.begin_capture("verify")
    editor.cancel_capture()
    assert not editor.is_capturing()


def test_cache_cleanup_preserves_non_generated_files(tmp_path):
    root = tmp_path / "_studio_cache"
    root.mkdir()
    (root / "line_align_1.wav").write_bytes(b"generated")
    (root / "song.kproj").write_bytes(b"project")
    (root / "source.wav").write_bytes(b"user source")
    assert clear_generated_cache(root) == []
    assert not (root / "line_align_1.wav").exists()
    assert (root / "song.kproj").exists()
    assert (root / "source.wav").exists()


def test_qsv_replaces_only_eligible_video_encoder():
    original = ["-i", "source.wav", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", "out.mp4"]
    result = qsv_export_arguments(original)
    assert "h264_qsv" in result
    assert "-crf" not in result and "-preset" not in result
    assert result[-1] == "out.mp4" and "aac" in result
    assert original[3] == "libx264"
    assert qsv_export_arguments(["-c:v", "prores_ks", "out.mov"]) == ["-c:v", "prores_ks", "out.mov"]


def test_density_survives_languages_scaling_and_page_switches(settings, app):
    dialog, window = settings
    dialog.show()
    for lang in ("zh", "zh-TW", "en"):
        dialog.combo_ui_lang.setCurrentIndex(dialog.combo_ui_lang.findData(lang))
        for scale in (100, 125, 150, 100):
            dialog._save("ui_scale", scale)
            for i in range(6):
                dialog.select_page(i)
                app.processEvents()
                assert dialog.width() == 1000
                assert dialog.pages.widget(i).width() <= 812
                assert dialog.pages.widget(i).minimumSizeHint().width() <= 812, (lang, scale, i, dialog._page_titles[dialog._PAGE_KEYS[i]].font().pixelSize(), dialog._page_titles[dialog._PAGE_KEYS[i]].font().pointSizeF(), dialog.styleSheet().split('QLabel#PreferencePageTitle')[1].split('}')[0], dialog._preference_base_qss.split('QLabel#PreferencePageTitle')[1].split('}')[0])
    assert "font-size: 15px" in dialog.styleSheet()
    dialog.hide()


def test_48k_output_resampling_is_continuous(app):
    import numpy as np
    from app.audio_mixer import _MixerIODevice
    class Engine:
        _output_rate = 48000
        sample = 0
        def _pull_mixed_frames(self, count):
            values = np.arange(self.sample, self.sample + count, dtype=np.float32) / 10000
            self.sample += count
            return np.column_stack((values, values))
    engine = Engine()
    device = _MixerIODevice(engine)
    chunks = [np.frombuffer(device.readData(7 * 4), dtype="<i2").reshape(-1,2) for _ in range(8)]
    actual = np.concatenate(chunks)[:,0]
    expected = np.rint(np.arange(56) * 44100 / 48000 / 10000 * 32767)
    assert np.max(np.abs(actual - expected)) <= 1


def test_action_registry_rebinding_restores_original_shortcut(app):
    from PySide6.QtGui import QAction, QKeySequence
    from app.preferences_runtime import install_shortcut_overrides
    window = QWidget()
    window.act_open = QAction(window)
    window.act_open.setShortcut(QKeySequence("Ctrl+O"))
    install_shortcut_overrides(window, {"open_project":"Ctrl+Alt+O"})
    assert window.act_open.shortcut().toString() == "Ctrl+Alt+O"
    install_shortcut_overrides(window, {})
    assert window.act_open.shortcut().toString() == "Ctrl+O"


def test_cache_does_not_remove_current_media_or_arbitrary_folder(tmp_path):
    root = tmp_path / "_studio_cache"
    root.mkdir()
    media = root / "line_align_active.wav"
    media.write_bytes(b"in use")
    assert clear_generated_cache(root, protected=[media]) == []
    assert media.exists()
    other = tmp_path / "user-folder"
    other.mkdir()
    user_media = other / "vocal_song.wav"
    user_media.write_bytes(b"user file")
    assert clear_generated_cache(other)
    assert user_media.exists()


def test_cpu_inference_and_resident_session_strategy(isolated_config, tmp_path, monkeypatch):
    import sys
    from test_gpu_acceleration import _make_fake_ort_module
    from ai_worker.onnx_runtime_host import ONNXSessionHost
    calls = []
    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            calls.append(providers)
            self.providers = [p[0] if isinstance(p, tuple) else p for p in providers]
        def get_providers(self):
            return self.providers
    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(Session))
    hw = make_placeholder_hardware("CPU")
    hw.has_nvidia_cuda = True
    hw.preferred_onnx_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    path = tmp_path / "model.onnx"
    path.write_bytes(b"dummy")
    preferences.save_preferences({"inference_device":"cpu", "vram_strategy":"resident"})
    try:
        first = ONNXSessionHost(hw)._create_ort_session(path, device="auto")
        second = ONNXSessionHost(hw)._create_ort_session(path, device="auto")
        assert first is second
        assert calls == [["CPUExecutionProvider"]]
        preferences.save_preferences({"inference_device":"auto", "vram_strategy":"balanced"})
        ONNXSessionHost(hw)._create_ort_session(path, device="auto")
        assert calls[-1][0][0] == "CUDAExecutionProvider"
        assert not ONNXSessionHost._resident_sessions
    finally:
        ONNXSessionHost._resident_sessions.clear()
