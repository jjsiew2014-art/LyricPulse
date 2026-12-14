"""Runtime integration for global preferences; no alternate shortcut event loop."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QKeySequence, QDesktopServices
from PySide6.QtWidgets import QApplication

from app.preferences import apply_preferences, load_preferences, patch_config, read_config


def initialize_preferences(window):
    apply_preferences(window)
    scale_interface(window, window.preferences["ui_scale"])
    try:
        cfg = read_config()
    except (ValueError, OSError):
        cfg = {}
    install_shortcut_overrides(window, cfg.get("shortcut_overrides", {}))
    import os
    if cfg.get("ui_lang") in ("zh", "zh-TW", "en") and "PYTEST_CURRENT_TEST" not in os.environ:
        window.set_language(cfg["ui_lang"])
    if window.preferences["reopen_last_project"]:
        path = cfg.get("last_project_path", "")
        if isinstance(path, str) and path and Path(path).is_file():
            def reopen():
                try:
                    if Path(path).is_file():
                        window.open_project_file(path, background=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    if hasattr(window, "_append_console_log"):
                        window._append_console_log(f"Cannot reopen last project: {exc}")
            QTimer.singleShot(0, window, reopen)


def scale_interface(root, percent):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QWidget
    scale = percent / 100.0
    for widget in [root, *root.findChildren(QWidget)]:
        current = widget.styleSheet()
        last = getattr(widget, "_preference_scaled_qss", None)
        if last is None or current != last:
            widget._preference_base_qss = current
        base = widget._preference_base_qss
        scaled = re.sub(r"(font-size:\s*)([0-9.]+)px", lambda m: f"{m[1]}{float(m[2]) * scale:g}px", base)
        widget._preference_scaled_qss = scaled
        if current != scaled:
            widget.setStyleSheet(scaled)
    if root.parentWidget() is None:
        if not hasattr(root, "_preference_base_font"):
            root._preference_base_font = QFont(root.font())
        font = QFont(root._preference_base_font)
        if font.pointSizeF() > 0:
            font.setPointSizeF(root._preference_base_font.pointSizeF() * scale)
        elif font.pixelSize() > 0:
            font.setPixelSize(round(root._preference_base_font.pixelSize() * scale))
        if root.font() != font:
            root.setFont(font)


def remember_project(path):
    try:
        patch_config({"last_project_path": str(path)})
    except (ValueError, OSError):
        pass


def install_shortcut_overrides(window, overrides):
    window._preference_shortcuts = dict(overrides) if isinstance(overrides, dict) else {}
    # Existing QAction shortcuts run before the NLE event filter. Keep them in sync too.
    action_map = {"new_open_save":"act_new", "open_project":"act_open", "save_project":"act_save", "save_as":"act_save_as", "undo_redo":"act_undo", "redo":"act_redo", "fullscreen":"act_fullscreen", "maximize_stage":"act_maximize_stage", "import_audio":"act_import_audio", "export_video":"act_export_video"}
    originals = getattr(window, "_preference_action_defaults", {})
    for aid, attr in action_map.items():
        action = getattr(window, attr, None)
        if action is not None:
            if aid not in originals:
                originals[aid] = list(action.shortcuts())
            custom = window._preference_shortcuts.get(aid)
            action.setShortcuts([QKeySequence(custom)] if custom else originals[aid])
    window._preference_action_defaults = originals

def _canonical(text):
    text = re.sub(r"\s*\([^)]*\)", "", text).strip()
    text = text.replace("←", "Left").replace("→", "Right").replace("↑", "Up").replace("↓", "Down")
    text = text.replace("⌘", "Meta+")
    if text.casefold() == "enter":
        text = "Return"
    return QKeySequence(text).toString(QKeySequence.SequenceFormat.PortableText).casefold()


def handle_preference_shortcut(window, event, is_release=False):
    """Return None for legacy dispatch; bool when a custom binding owns this key.

    Multi-command legacy IDs retain their primary command; new independent rows expose
    every secondary keyboard action without invalidating existing config files.
    """
    overrides = getattr(window, "_preference_shortcuts", {})
    if not overrides:
        return None
    if event.key() == Qt.Key.Key_Escape:
        return None
    key = event.keyCombination()
    text = _canonical(QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText))
    tap_active = window.tap_controller.state.active
    for aid, shortcut in overrides.items():
        if text != _canonical(shortcut):
            continue
        if aid in ("rest", "undo_tap") and not tap_active:
            return None
        if aid == "play" and tap_active and text == _canonical("Space"):
            continue
        if is_release:
            if aid == "tap" and tap_active and not event.isAutoRepeat():
                window._on_tap_release()
            return True
        if event.isAutoRepeat() and aid not in ("frame", "line", "prev_next_tok", "shift_line"):
            return True
        tl = window.timeline_widget
        callbacks = {
            "play": lambda: window._toggle_play(), "tap": lambda: window._on_tap_press(),
            "pause": lambda: window._pause_playback(),
            "play_forward": lambda: (window.set_playback_speed(1.0), window._toggle_play() if not window._is_playing else None),
            "rest": lambda: window._on_tap_rest_or_end(), "undo_tap": lambda: window._on_tap_step_back(),
            "fit": lambda: tl.zoom_to_fit(), "split_merge": lambda: tl.split_selected_token(),
            "merge": lambda: tl.merge_selected_token_with_next(), "verify": lambda: tl.verify_selected_token(),
            "select_tool": lambda: window._set_timeline_edit_mode("select"),
            "razor_tool": lambda: window._set_timeline_edit_mode("razor"),
            "frame": lambda: window._nudge_playhead(-40), "frame_next": lambda: window._nudge_playhead(40),
            "line": lambda: tl.select_adjacent_line(-1), "line_next": lambda: tl.select_adjacent_line(1),
            "prev_next_tok": lambda: tl.select_adjacent_token(-1), "next_tok": lambda: tl.select_adjacent_token(1),
            "shift_line": lambda: tl.nudge_selected_line(-50), "shift_line_next": lambda: tl.nudge_selected_line(50),
            "new_open_save": lambda: window._new_project(), "undo_redo": lambda: window._undo(),
            "open_project": lambda: window._open_project_dialog(), "save_project": lambda: window._save_project_quick(),
            "save_as": lambda: window._save_project_dialog(), "redo": lambda: window._redo(),
            "fullscreen": lambda: window._toggle_stage_fullscreen(), "maximize_stage": lambda: window._toggle_stage_maximize(),
            "import_audio": lambda: window.act_import_audio.trigger(), "export_video": lambda: window.act_export_video.trigger(),
        }
        callback = callbacks.get(aid)
        if callback:
            callback()
            return True
    # Suppress only the replaced primary keys; contextual Space/J defaults are untouched
    # if the corresponding recording/playback action is inactive.
    mod = "Meta+" if sys.platform == "darwin" else "Ctrl+"
    primary = {"play": "Space", "pause":"K", "play_forward":"L", "tap": "J", "rest": "Return", "undo_tap": "Backspace",
               "frame": "Left", "frame_next":"Right", "line": "Up", "line_next":"Down", "prev_next_tok": ",", "next_tok":".", "split_merge": "S", "merge":"M",
               "verify": "Shift+V", "select_tool": "V", "razor_tool": "C", "shift_line": ";", "shift_line_next":"'", "fit": "F", "new_open_save": mod + "N", "open_project":mod + "O", "save_project":mod + "S", "save_as":"Shift+" + mod + "S",
               "undo_redo": mod + "Z", "redo":"Shift+" + mod + "Z", "fullscreen": "F11", "maximize_stage":"`", "import_audio":mod + "I", "export_video":mod + "M"}
    for aid in overrides:
        if aid == "play" and tap_active:
            continue
        if aid in ("rest", "undo_tap") and not tap_active:
            continue
        if text == _canonical(primary.get(aid, "")) or (aid == "tap" and tap_active and text == _canonical("Space")):
            return True
    return None


_GENERATED = re.compile(r"^(?:line_align_|aligned_|vocal_|inst_|instrumental_|stretch_|stretched_|mix_|audio_|preview_|render_|separated_|source_|bg_|ab_).+\.(?:wav|png|jpg|jpeg|npz|npy|mp4|mov)$", re.I)


def generated_cache_files(directory):
    """Conservative ownership predicate: direct generated files, never arbitrary subfolders."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink():
        return []
    return [p for p in root.iterdir() if not p.is_symlink() and p.is_file() and _GENERATED.match(p.name)]


def clear_generated_cache(directory, limit_bytes=0, protected=()):
    if Path(directory).name not in ("_studio_cache", "lyricpulse_cache", "karaoke_studio_cache"):
        return ["Cache cleanup requires a managed _studio_cache directory."]
    protected = {str(Path(p).resolve()) for p in protected if p}
    failures = []
    try:
        candidates = generated_cache_files(directory)
    except OSError as exc:
        return [str(exc)]
    files = []
    for path in candidates:
        try:
            if str(path.resolve()) not in protected:
                stat = path.stat()
                files.append((path, stat.st_mtime, stat.st_size))
        except OSError as exc:
            failures.append(str(exc))
    total = sum(size for _, _, size in files)
    for path, _, size in sorted(files, key=lambda item: item[1]):
        if limit_bytes and total <= limit_bytes:
            break
        try:
            path.unlink()
            total -= size
        except OSError as exc:
            failures.append(str(exc))
    return failures


def protected_media_paths(window):
    result = set()
    def collect(value):
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        elif isinstance(value, str) and Path(value).suffix.lower() in (".wav", ".mp4", ".mov", ".png", ".jpg", ".mp3", ".flac"):
            result.add(value)
    collect(getattr(window, "project", {}))
    for attr in ("_audio_path", "_active_playback_path", "_playback_source_path", "_bg_media_path", "_inst_override_path"):
        collect(getattr(window, attr, None))
    return result


def maintain_cache(window):
    if getattr(window, "_is_playing", False) or (hasattr(window, "_processing_busy") and window._processing_busy()):
        return
    from app.preferences import cache_directory
    preferences = getattr(window, "preferences", load_preferences())
    clear_generated_cache(cache_directory(), preferences["cache_limit_gb"] * 1024**3, protected_media_paths(window))


def qsv_export_arguments(arguments):
    args = list(arguments)
    try:
        index = args.index("-c:v") + 1
    except ValueError:
        return args
    if args[index] not in ("libx264", "libx265", "h264_nvenc", "hevc_nvenc", "h264_videotoolbox", "hevc_videotoolbox"):
        return args
    hevc = args[index] in ("libx265", "hevc_nvenc", "hevc_videotoolbox")
    args[index] = "hevc_qsv" if hevc else "h264_qsv"
    for flag in ("-preset", "-cq", "-crf", "-allow_sw"):
        while flag in args:
            idx = args.index(flag)
            del args[idx:idx+2]
    args[-1:-1] = ["-global_quality", "22" if hevc else "20"]
    return args


def after_export(window, output):
    preference = getattr(window, "preferences", load_preferences())["export_after"]
    if preference == "folder":
        path = Path(output)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if path.is_dir() else path.parent)))
    elif preference == "sound":
        QApplication.beep()
