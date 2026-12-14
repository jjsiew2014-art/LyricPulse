"""Offline, offscreen validation of the actual frozen application, not its venv.

Usage: LyricPulse.exe --self-test --self-test-report <writable path.json>
Runs with isolated configuration/model/cache directories and does not download
weights, touch existing projects, show windows, or acquire the GUI instance lock.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace


def _varint(value: int) -> bytes:
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _field(number: int, value: bytes | int) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint((number << 3) | 2) + _varint(len(value)) + value


def identity_onnx_model() -> bytes:
    # ONNX protobuf: IR 8, opset 13, float32[1] Identity. No exporter/runtime
    # dependency on the onnx Python distribution is needed for inference.
    tensor_type = _field(1, 1) + _field(2, _field(1, _field(1, 1)))
    def value_info(name: bytes) -> bytes:
        return _field(1, name) + _field(2, _field(1, tensor_type))
    node = _field(1, b"X") + _field(2, b"Y") + _field(4, b"Identity")
    graph = _field(1, node) + _field(2, b"LyricPulseSmoke") + _field(11, value_info(b"X")) + _field(12, value_info(b"Y"))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 13))


def self_test_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LyricPulse offline release self-test")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-report", required=True)
    args = parser.parse_args(argv)
    report_path = Path(args.self_test_report).expanduser().resolve()
    report = {"frozen": bool(getattr(sys, "frozen", False)), "platform": platform.system(),
              "architecture": platform.machine(), "python": platform.python_version(),
              "checks": [], "limitations": ["No real model weights downloaded or inferred",
              "Offscreen validation is not an external-machine or macOS signing acceptance test"]}

    def check(name, operation):
        try:
            value = operation()
            report["checks"].append({"name": name, "ok": True, "detail": value})
        except Exception:
            report["checks"].append({"name": name, "ok": False, "error": traceback.format_exc()})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    with tempfile.TemporaryDirectory(prefix="LyricPulse release test ") as temp:
        work = Path(temp)
        for key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "XDG_CONFIG_HOME"):
            os.environ[key] = str(work / "profile")
        os.environ["LYRICPULSE_MODELS_DIR"] = str(work / "models")
        os.environ.pop("KARAOKE_STUDIO_MODELS_DIR", None)
        from ai_worker.platform_utils import resolve_binary, subprocess_no_window_kwargs
        from PySide6.QtWidgets import QApplication
        application = QApplication.instance() or QApplication(["LyricPulse-release-self-test"])

        def binaries():
            versions = {}
            for name in ("ffmpeg", "ffprobe"):
                path = resolve_binary(name)
                assert path, f"Missing {name}"
                if report["frozen"]:
                    Path(path).resolve().relative_to(Path(sys._MEIPASS).resolve())
                result = subprocess.run([path, "-version"], capture_output=True, text=True,
                                        encoding="utf-8", errors="replace", timeout=20,
                                        **subprocess_no_window_kwargs())
                assert result.returncode == 0, result.stderr
                versions[name] = result.stdout.splitlines()[0]
            result = subprocess.run([resolve_binary("ffmpeg"), "-hide_banner", "-filters"],
                                    capture_output=True, text=True, timeout=20,
                                    **subprocess_no_window_kwargs())
            assert result.returncode == 0 and " ass " in result.stdout, "FFmpeg libass filter is unavailable"
            return versions
        check("bundled_ffmpeg_ffprobe_libass", binaries)

        def fonts():
            from app.ui.theme import register_platform_font_substitutions
            from app.bundled_fonts import FALLBACK_FAMILY
            from PySide6.QtGui import QFont, QFontDatabase, QRawFont
            register_platform_font_substitutions()
            assert FALLBACK_FAMILY in QFontDatabase.families(), "Bundled CJK font not registered"
            raw = QRawFont.fromFont(QFont(FALLBACK_FAMILY, 24))
            assert raw.isValid()
            text = "原野层層草如茵ㄩㄢㄧㄝㄘㄥㄠㄖㄨㄣˊˇˋ˙āéǐǒǔǜ"
            missing = [ch for ch in text if not raw.supportsCharacter(ord(ch))]
            assert not missing, f"Missing CJK/Bopomofo/tone glyphs: {missing}"
            return FALLBACK_FAMILY
        check("bundled_cjk_bopomofo_latin_glyphs", fonts)

        def phonetics():
            from app.phonetics import generate_phonetics
            text = "原野層層草如茵"
            results = {s: list(generate_phonetics(text, s)) for s in ("pinyin", "bopomofo", "jyutping")}
            assert results["pinyin"] == ["yuán", "yě", "céng", "céng", "cǎo", "rú", "yīn"]
            assert results["bopomofo"] == ["ㄩㄢˊ", "ㄧㄝˇ", "ㄘㄥˊ", "ㄘㄥˊ", "ㄘㄠˇ", "ㄖㄨˊ", "ㄧㄣ"]
            assert results["jyutping"] == ["jyun4", "je5", "cang4", "cang4", "cou2", "jyu4", "jan1"]
            return results
        check("three_phonetic_schemes_and_bundled_dictionaries", phonetics)

        def native_project():
            import karaoke_pybridge as bridge
            project = json.loads(bridge.default_project_json())
            project["style_preset"]["fps"] = 23.976
            database = bridge.PyProjectDatabase(str(work / "工程 sample.kproj"))
            database.save_project(json.dumps(project), "release_smoke", True)
            assert json.loads(database.load_project())["style_preset"]["fps"] == 23.976
            del database
            args = bridge.build_ffmpeg_export_args("windows_cpu", json.dumps({"mode": "transparent_qtrle_mov", "output_path": "sample.mov"}), 64, 32, 23.976, False, False)
            assert args[args.index("-r") + 1] == "24000/1001"
            return "Native bridge, SQLite project and exact NTSC clock passed"
        check("native_bridge_project_roundtrip_and_ntsc", native_project)

        def cpu_inference():
            import numpy as np
            import onnxruntime as ort
            session = ort.InferenceSession(identity_onnx_model(), providers=["CPUExecutionProvider"])
            output = session.run(None, {"X": np.array([3.0], dtype=np.float32)})[0]
            assert np.array_equal(output, np.array([3.0], dtype=np.float32))
            import ctranslate2
            compute_types = ctranslate2.get_supported_compute_types("cpu")
            assert compute_types
            import faster_whisper
            return {"onnxruntime": ort.__version__, "providers": session.get_providers(),
                    "ctranslate2": ctranslate2.__version__, "cpu_compute_types": sorted(compute_types),
                    "faster_whisper": faster_whisper.__version__}
        check("actual_onnx_cpu_inference_and_whisper_native_runtime", cpu_inference)

        def sidecar():
            import numpy as np
            from ai_worker.worker_server import AIWorkerSidecar
            with AIWorkerSidecar() as worker:
                pong = worker.ping()
                assert pong["status"] == "ok" and pong["pid"] != os.getpid()
                runtime = worker.probe_runtime()
                assert runtime.get("onnxruntime_version") and "CPUExecutionProvider" in runtime.get("onnxruntime_providers", []), "Worker could not load its native ONNX CPU runtime"
                result = worker.analyze_shared_audio(np.full((2048, 2), 0.25, dtype=np.float32), 16000)
                assert result
            return "Separate worker process, native runtime probe, JSON-RPC pipes and shared PCM buffer passed"
        check("ai_sidecar_json_rpc_and_shared_memory", sidecar)

        def render():
            import karaoke_pybridge
            from fractions import Fraction
            from app.ui.karaoke_preview_widget import KaraokeFrameRenderer, VideoRenderPipeline
            from ai_worker.media_io import probe_media_info
            project = json.loads(karaoke_pybridge.default_project_json())
            project["duration_ms"] = 400
            project["style_preset"]["fps"] = 29.97
            project["style_preset"]["font_family"] = "Noto Sans CJK TC"
            project["style_preset"]["font_size"] = 36
            project["style_preset"]["ruby"].update(enabled=True, scheme="bopomofo", font_family="Noto Sans CJK TC", follow_main_font=False)
            project["lines"] = [{"id": "release-smoke", "start_ms": 0, "end_ms": 400,
                                 "tokens": [{"id": f"t{i}", "text": ch, "lang": "zh", "start_ms": i * 50,
                                             "end_ms": (i + 1) * 50, "ruby": None}
                                            for i, ch in enumerate("原野層層草如茵")]}]
            pipeline = VideoRenderPipeline.__new__(VideoRenderPipeline)
            pipeline.renderer = KaraokeFrameRenderer()
            pipeline.hw = SimpleNamespace(ffmpeg_path=resolve_binary("ffmpeg"), target_platform="windows_cpu", has_nvenc=False, has_videotoolbox=False)
            pipeline.last_export_stats = {}
            output = work / "字幕 render.mov"
            pipeline._export_video_unpublished(project, {"mode": "transparent_qtrle_mov", "output_path": str(output)}, width=640, height=360)
            result = subprocess.run([resolve_binary("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", str(output)], capture_output=True, text=True, timeout=30, **subprocess_no_window_kwargs())
            assert result.returncode == 0, result.stderr
            stream = json.loads(result.stdout)["streams"][0]
            assert Fraction(stream["avg_frame_rate"]) == Fraction(30000, 1001)
            assert probe_media_info(str(output))["fps"] == 29.97
            return stream
        check("real_qt_rgba_video_render_unicode_paths_and_reimport", render)

        def startup_language():
            from app.first_run import FIRST_RUN_SETTINGS, canonical_language, initialize_first_run_language
            from app.preferences import read_config
            install_dir = Path(sys.executable).parent if report["frozen"] else work / "first-launch"
            seed = install_dir / FIRST_RUN_SETTINGS
            expected = "en"
            if seed.is_file():
                expected = canonical_language(json.loads(seed.read_text(encoding="utf-8-sig")).get("ui_lang")) or "en"
            assert initialize_first_run_language(install_dir) == expected
            assert read_config()["ui_lang"] == expected
            return {"expected": expected, "saved": read_config()["ui_lang"]}
        check("installer_first_run_language", startup_language)

        def inspector():
            from app.ui.main_window import LyricPulseWindow
            from app.ui.settings_dialog import SettingsDialog
            from app.ui.project_settings_dialog import ProjectSettingsDialog
            from app.frame_rates import FRAME_RATE_CHOICES
            window = LyricPulseWindow()
            from app.preferences import read_config
            assert window.ui_lang == read_config()["ui_lang"], "First window did not apply the installer language"
            try:
                settings = SettingsDialog(window)
                assert not settings.isVisible()
                project_settings = ProjectSettingsDialog(window, window)
                assert all(project_settings.combo_fps.findData(rate) >= 0 for rate in FRAME_RATE_CHOICES)
                settings.close()
                project_settings.close()
            finally:
                window._is_dirty = False
                window.close()
                application.processEvents()
            return "Main window and settings construct offscreen; all nine frame rates present"
        check("offscreen_editor_and_settings_construction", inspector)
        application.processEvents()
    report["ok"] = all(item["ok"] for item in report["checks"])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1
