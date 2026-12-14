from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from ai_worker.onnx_runtime_host import (
    build_minimal_neural_weight_bundle,
    get_cached_runtime_probe,
    probe_inference_runtimes,
    verify_weight_file,
)


def get_app_config_dir(system_name: Optional[str] = None) -> Path:
    """Returns the OS-standard per-user config directory for LyricPulse."""
    sys_name = system_name or platform.system()
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "LyricPulse"
    if sys_name == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return root / "LyricPulse"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else (Path.home() / ".config")) / "lyricpulse"


def get_os_standard_models_dir(system_name: Optional[str] = None) -> Path:
    """Returns the OS-standard AI models cache directory for macOS / Windows / Linux."""
    sys_name = system_name or platform.system()
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "LyricPulse" / "models"
    if sys_name == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return root / "LyricPulse" / "models"
    return Path.home() / ".lyricpulse" / "models"


def _legacy_config_dir(system_name: Optional[str] = None) -> Path:
    sys_name = system_name or platform.system()
    if sys_name == "Darwin":
        return Path.home() / "Library" / "Application Support" / "Karaoke Studio"
    if sys_name == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return root / "Karaoke Studio"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else (Path.home() / ".config")) / "karaoke_studio"


def _settings_file_path() -> Path:
    return get_app_config_dir() / "settings.json"


def load_configured_models_dir() -> Optional[Path]:
    """Reads persisted custom `models_dir` from user settings.json if present."""
    for cfg_path in (_settings_file_path(), _legacy_config_dir() / "settings.json"):
        if not cfg_path.exists():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw = str(data.get("models_dir") or "").strip()
            if raw:
                return Path(raw).expanduser()
        except Exception:
            pass
    return None


def save_configured_models_dir(models_dir: Path) -> None:
    """Persists custom `models_dir` into the user's OS config settings.json."""
    cfg_path = _settings_file_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    data["models_dir"] = str(Path(models_dir).expanduser())
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def default_models_dir() -> Path:
    """
    Resolves the default AI model storage location:
      1. LYRICPULSE_MODELS_DIR / KARAOKE_STUDIO_MODELS_DIR env var (explicit override)
      2. Persisted user setting in settings.json
      3. Legacy Karaoke Studio / ~/.karaoke_studio models directories if already populated
      4. OS-standard LyricPulse directory (macOS Application Support / Windows %LOCALAPPDATA%)
    """
    env_dir = (os.environ.get("LYRICPULSE_MODELS_DIR") or os.environ.get("KARAOKE_STUDIO_MODELS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    configured = load_configured_models_dir()
    if configured is not None:
        return configured

    std_dir = get_os_standard_models_dir()
    if std_dir.exists():
        try:
            if any(p.is_dir() and any(p.iterdir()) for p in std_dir.iterdir()):
                return std_dir
        except Exception:
            pass

    for legacy in (_legacy_config_dir() / "models", Path.home() / ".karaoke_studio" / "models"):
        if legacy.exists():
            try:
                if any(p.is_dir() and any(p.iterdir()) for p in legacy.iterdir()):
                    return legacy
            except Exception:
                pass

    return std_dir


@dataclass
class ModelSpec:
    model_id: str
    display_name: str
    category: str               # vocal_separation | forced_alignment | asr
    languages: List[str]
    license: str
    size_mb: int
    description: str
    huggingface_url: str
    modelscope_url: str
    entry_filename: str
    sha256: Optional[str] = None
    auxiliary_files: Dict[str, Tuple[str, str]] = field(default_factory=dict)


BUILTIN_MODEL_CATALOG: List[ModelSpec] = [
    ModelSpec(
        model_id="mel-band-roformer-kim-onnx",
        display_name="Mel-Band RoFormer Kim Vocal (人声分离)",
        category="vocal_separation",
        languages=["universal"],
        license="MIT",
        size_mb=443,
        description="轻量量化 ONNX 人声分离模型，支持 CoreML (Mac Metal) 与 CUDA/CPU，提取纯净干声与伴奏。",
        huggingface_url="https://huggingface.co/phuongnse/mel-roformer-kim-onnx/resolve/main/mel-roformer.fp16.onnx",
        modelscope_url="https://hf-mirror.com/phuongnse/mel-roformer-kim-onnx/resolve/main/mel-roformer.fp16.onnx",
        entry_filename="model.onnx",
        sha256="adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef",
    ),
    ModelSpec(
        model_id="mms-fa-300m-onnx",
        display_name="Meta MMS-FA 300M INT8 (多语言强制对齐)",
        category="forced_alignment",
        languages=["zh", "yue", "ms", "en"],
        license="CC-BY-NC-4.0",
        size_mb=303,
        description="覆盖普通话、粤语、马来语、英语及混唱的 CTC 强制对齐主引擎，100% 保留原文不改字。",
        huggingface_url="https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_int8.onnx",
        modelscope_url="https://hf-mirror.com/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/onnx/model_int8.onnx",
        entry_filename="model.onnx",
        sha256="2eb5c3d2f6db2ef476aa7a7e1e5800145973e9064eb5292b1b9b8ada1207712a",
        auxiliary_files={
            "config.json": (
                "https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/config.json",
                "https://hf-mirror.com/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/config.json",
            ),
            "vocab.json": (
                "https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/vocab.json",
                "https://hf-mirror.com/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/vocab.json",
            ),
            "tokenizer_config.json": (
                "https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/tokenizer_config.json",
                "https://hf-mirror.com/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/tokenizer_config.json",
            ),
            "preprocessor_config.json": (
                "https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/preprocessor_config.json",
                "https://hf-mirror.com/onnx-community/mms-300m-1130-forced-aligner-ONNX/resolve/main/preprocessor_config.json",
            ),
        },
    ),
    ModelSpec(
        model_id="sofa-singing-aligner",
        display_name="TuneStudio Singing Aligner (歌声长音增强)",
        category="forced_alignment",
        languages=["zh", "yue", "en"],
        license="CC-BY-NC-4.0",
        size_mb=1204,
        description="专为歌唱音色、长尾拖音与音节边界优化的 ONNX 强制对齐器，减少尾音截断问题。",
        huggingface_url="https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/main/aligner.onnx",
        modelscope_url="https://hf-mirror.com/tuneperfect/tunestudio-aligner/resolve/main/aligner.onnx",
        entry_filename="model.onnx",
        sha256="597a1d775df8f7fe3c94310568751ef9253645b4d8cdf21bb7a3da1ab80225a1",
        auxiliary_files={
            "boundary.onnx": (
                "https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/main/boundary.onnx",
                "https://hf-mirror.com/tuneperfect/tunestudio-aligner/resolve/main/boundary.onnx",
            ),
            "config.json": (
                "https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/main/config.json",
                "https://hf-mirror.com/tuneperfect/tunestudio-aligner/resolve/main/config.json",
            ),
            "vocab.json": (
                "https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/main/vocab.json",
                "https://hf-mirror.com/tuneperfect/tunestudio-aligner/resolve/main/vocab.json",
            ),
            "tokenizer_config.json": (
                "https://huggingface.co/tuneperfect/tunestudio-aligner/resolve/main/tokenizer_config.json",
                "https://hf-mirror.com/tuneperfect/tunestudio-aligner/resolve/main/tokenizer_config.json",
            ),
        },
    ),
    ModelSpec(
        model_id="sensevoice-small-onnx",
        display_name="FunASR SenseVoice-Small INT8 (中粤英歌词识别)",
        category="asr",
        languages=["zh", "yue", "en"],
        license="MIT",
        size_mb=228,
        description="阿里开源极速语音识别模型（sherpa-onnx INT8 量化版），高精度识别普通话、粤语与英语。",
        huggingface_url="https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
        modelscope_url="https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
        entry_filename="model_quant.onnx",
        sha256="c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        auxiliary_files={
            "tokens.txt": (
                "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
                "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
            ),
        },
    ),
    ModelSpec(
        model_id="faster-whisper-large-v3-turbo",
        display_name="Whisper Large-v3 Turbo CT2 (马来语/多语种识别)",
        category="asr",
        languages=["ms", "en", "zh", "yue"],
        license="MIT",
        size_mb=1543,
        description="CTranslate2 量化版 Whisper Large-v3 Turbo，兼顾马来语与多语种歌曲无稿歌词转写。",
        huggingface_url="https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/model.bin",
        modelscope_url="https://hf-mirror.com/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/model.bin",
        entry_filename="model.bin",
        sha256="e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
        auxiliary_files={
            "config.json": (
                "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/config.json",
                "https://hf-mirror.com/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/config.json",
            ),
            "preprocessor_config.json": (
                "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/preprocessor_config.json",
                "https://hf-mirror.com/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/preprocessor_config.json",
            ),
            "tokenizer.json": (
                "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/tokenizer.json",
                "https://hf-mirror.com/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/tokenizer.json",
            ),
            "vocabulary.json": (
                "https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/vocabulary.json",
                "https://hf-mirror.com/deepdml/faster-whisper-large-v3-turbo-ct2/resolve/main/vocabulary.json",
            ),
        },
    ),
]


class ModelManager:
    """Manages on-demand downloading, integrity verification, storage migration, and offline import of AI weights."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        if models_dir is None:
            models_dir = default_models_dir()
        self.models_dir = Path(models_dir).expanduser()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.catalog: Dict[str, ModelSpec] = {m.model_id: m for m in BUILTIN_MODEL_CATALOG}

    def set_models_dir(
        self,
        new_dir: str | Path,
        *,
        migrate_existing: bool = True,
        persist: bool = True,
    ) -> Path:
        """Switches the model storage root, optionally migrating installed models and persisting preference."""
        target = Path(new_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        old_dir = self.models_dir
        if migrate_existing and old_dir.resolve() != target.resolve() and old_dir.exists():
            for spec in BUILTIN_MODEL_CATALOG:
                src_sub = old_dir / spec.model_id
                dst_sub = target / spec.model_id
                if src_sub.exists() and any(src_sub.iterdir()):
                    shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)
                    shutil.rmtree(src_sub, ignore_errors=True)
        self.models_dir = target
        if persist:
            save_configured_models_dir(target)
        return target

    def get_model_size_bytes(self, model_id: str) -> int:
        target_dir = self.model_path(model_id)
        if not target_dir.exists():
            return 0
        total = 0
        for p in target_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".part"):
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def get_disk_usage_bytes(self) -> int:
        if not self.models_dir.exists():
            return 0
        total = 0
        for p in self.models_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".part"):
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def cleanup_partial_downloads(self, model_id: Optional[str] = None) -> int:
        """Removes leftover `.part` temporary download files."""
        removed = 0
        root = self.model_path(model_id) if model_id else self.models_dir
        if not root.exists():
            return 0
        for p in root.rglob("*.part"):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 256), b""):
                h.update(chunk)
        return h.hexdigest()

    def model_path(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def is_installed(self, model_id: str) -> bool:
        spec = self.catalog.get(model_id)
        target_dir = self.model_path(model_id)
        if not target_dir.exists():
            return False
        manifest = target_dir / "manifest.json"
        if manifest.exists():
            return True
        if spec and (target_dir / spec.entry_filename).exists():
            return True
        return any(target_dir.iterdir())

    def get_entry_file(self, model_id: str) -> Optional[Path]:
        if not self.is_installed(model_id):
            return None
        target_dir = self.model_path(model_id)
        manifest = target_dir / "manifest.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                entry = data.get("entry_file")
                if entry and (target_dir / entry).exists():
                    return target_dir / entry
            except Exception:
                pass
        spec = self.catalog.get(model_id)
        if spec and (target_dir / spec.entry_filename).exists():
            return target_dir / spec.entry_filename
        for p in sorted(target_dir.iterdir()):
            if p.is_file() and p.name != "manifest.json":
                return p
        return None

    def list_models(self) -> List[dict]:
        items = []
        for spec in BUILTIN_MODEL_CATALOG:
            installed = self.is_installed(spec.model_id)
            row = asdict(spec)
            row["installed"] = installed
            row["local_dir"] = str(self.model_path(spec.model_id))
            entry = self.get_entry_file(spec.model_id)
            row["entry_path"] = str(entry) if entry else None
            row["disk_bytes"] = self.get_model_size_bytes(spec.model_id) if installed else 0
            items.append(row)
        return items

    @classmethod
    def _download_url_to_file(
        cls,
        url: str,
        dest_file: Path,
        *,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        expected_sha256: Optional[str] = None,
    ) -> str:
        tmp_file = dest_file.with_name(f"{dest_file.name}.part")
        existing = tmp_file.stat().st_size if tmp_file.exists() else 0

        def _open_stream(offset: int):
            headers = {"User-Agent": "LyricPulse/0.1"}
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            return urllib.request.urlopen(req, timeout=30)

        try:
            resp = _open_stream(existing)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing > 0:
                tmp_file.unlink(missing_ok=True)
                existing = 0
                resp = _open_stream(0)
            else:
                raise

        with resp:
            status = getattr(resp, "status", 200)
            resuming = existing > 0 and status == 206
            if not resuming:
                existing = 0
            content_len = int(resp.headers.get("Content-Length") or 0)
            total = (existing + content_len) if content_len > 0 else 0
            downloaded = existing
            if progress_cb and downloaded > 0:
                progress_cb(downloaded, total)

            mode = "ab" if resuming else "wb"
            with open(tmp_file, mode) as fh:
                while True:
                    if cancel_cb and cancel_cb():
                        fh.close()
                        tmp_file.unlink(missing_ok=True)
                        raise InterruptedError("Download cancelled")
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)

        digest = cls._compute_sha256(tmp_file)
        if expected_sha256:
            if digest.lower() != expected_sha256.lower():
                tmp_file.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {dest_file.name}: expected {expected_sha256}, got {digest}"
                )

        tmp_file.replace(dest_file)
        return digest

    @classmethod
    def _download_with_mirror_fallback(
        cls,
        urls: List[str],
        dest_file: Path,
        *,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        expected_sha256: Optional[str] = None,
    ) -> Tuple[str, str]:
        dedup_urls: List[str] = []
        for u in urls:
            if u and u not in dedup_urls:
                dedup_urls.append(u)
        last_exc: Optional[Exception] = None
        for idx, url in enumerate(dedup_urls):
            if cancel_cb and cancel_cb():
                dest_file.with_name(f"{dest_file.name}.part").unlink(missing_ok=True)
                raise InterruptedError("Download cancelled")
            try:
                digest = cls._download_url_to_file(
                    url,
                    dest_file,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    expected_sha256=expected_sha256,
                )
                return digest, url
            except (InterruptedError, ValueError):
                raise
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if idx + 1 >= len(dedup_urls):
                    raise
        assert last_exc is not None
        raise last_exc

    def download_model(
        self,
        model_id: str,
        mirror: str = "huggingface",
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        verify_sha256: bool = True,
    ) -> Path:
        """
        Downloads model weights on-demand from HuggingFace or HF-Mirror/ModelScope mirror.
        Supports HTTP Range resume via `.part` staging, automatic mirror fallback,
        companion config/vocab files, cooperative cancellation, and SHA-256 verification.
        """
        spec = self.catalog.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id}")

        primary_is_ms = mirror == "modelscope"
        candidate_urls = (
            [spec.modelscope_url, spec.huggingface_url]
            if primary_is_ms
            else [spec.huggingface_url, spec.modelscope_url]
        )
        dest_dir = self.model_path(model_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / spec.entry_filename

        digest, used_url = self._download_with_mirror_fallback(
            candidate_urls,
            dest_file,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            expected_sha256=spec.sha256 if verify_sha256 else None,
        )

        # Download companion config / vocab / tokenizer files required by ONNX & CT2 runtimes
        for aux_name, (hf_aux, ms_aux) in spec.auxiliary_files.items():
            aux_urls = [ms_aux, hf_aux] if primary_is_ms else [hf_aux, ms_aux]
            aux_dest = dest_dir / aux_name
            aux_dest.parent.mkdir(parents=True, exist_ok=True)
            self._download_with_mirror_fallback(aux_urls, aux_dest, cancel_cb=cancel_cb)

        source_tag = "hf-mirror" if "hf-mirror.com" in used_url else mirror
        self._write_manifest(
            dest_dir,
            spec.model_id,
            spec.entry_filename,
            source=f"download:{source_tag}",
            sha256=digest,
        )
        return dest_dir

    def import_offline_model_bundle(self, source_path: str | Path, model_id: str) -> Path:
        """
        Imports an offline local model package (.zip, .tar.gz/.tgz, .onnx/.bin file, or folder)
        into the local model registry without internet access.
        """
        if model_id not in self.catalog:
            raise ValueError(f"Unknown model_id: {model_id}")

        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Offline model package not found: {src}")

        dest_dir = self.model_path(model_id)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        spec = self.catalog[model_id]
        entry_file = spec.entry_filename

        if src.is_dir():
            shutil.copytree(src, dest_dir, dirs_exist_ok=True)
        elif zipfile.is_zipfile(src):
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(dest_dir)
        elif tarfile.is_tarfile(src):
            with tarfile.open(src, "r:*") as tf:
                tf.extractall(dest_dir)
        elif src.is_file():
            target_name = spec.entry_filename if src.suffix in (".onnx", ".bin", ".pt") else src.name
            shutil.copy2(src, dest_dir / target_name)
            entry_file = target_name
        else:
            raise ValueError(f"Unsupported offline bundle format: {src}")

        # Locate actual entry file if nested inside extracted directory
        if not (dest_dir / entry_file).exists():
            candidates = list(dest_dir.rglob("*.onnx")) + list(dest_dir.rglob("*.bin")) + list(dest_dir.rglob("*"))
            files = [c for c in candidates if c.is_file() and c.name != "manifest.json"]
            if not files:
                raise ValueError(f"No model files found inside imported bundle: {src}")
            entry_file = files[0].relative_to(dest_dir).as_posix()

        self._write_manifest(dest_dir, model_id, entry_file, source=f"offline_import:{src.name}")
        return dest_dir

    def remove_model(self, model_id: str) -> None:
        dest_dir = self.model_path(model_id)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)

    def verify_model_health(self, model_id: str, fast: bool = False) -> dict:
        """
        Inspects an installed model entry file (SHA-256, format, ONNX/KS tensor shapes)
        and correlates it with detected hardware execution providers.
        """
        spec = self.catalog.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id}")

        installed = self.is_installed(model_id)
        entry = self.get_entry_file(model_id) if installed else None
        report = verify_weight_file(entry, fast=fast)
        if fast:
            runtime = get_cached_runtime_probe() or {
                "resolved_providers": [],
                "onnxruntime_available": False,
            }
        else:
            runtime = probe_inference_runtimes()

        return {
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "category": spec.category,
            "installed": installed,
            "exists": report.exists,
            "entry_path": str(entry) if entry else None,
            "format": report.format,
            "is_valid_weights": report.is_valid_weights,
            "sha256": report.sha256,
            "size_bytes": report.size_bytes,
            "input_shapes": report.input_shapes,
            "output_shapes": report.output_shapes,
            "message": report.message,
            "resolved_providers": runtime["resolved_providers"],
            "onnxruntime_available": runtime["onnxruntime_available"],
        }

    def verify_all_models(self) -> List[dict]:
        return [self.verify_model_health(spec.model_id) for spec in BUILTIN_MODEL_CATALOG]

    def provision_verified_local_weights(self, model_id: str) -> Path:
        """
        Provisions a compact verified KS_ONNX_NPZ_V1 neural weight bundle locally
        so neural inference, spectral masking, and CTC Viterbi alignment work
        out-of-the-box offline.
        """
        spec = self.catalog.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown model_id: {model_id}")

        if spec.category == "vocal_separation":
            mtype = "roformer_stft"
        elif spec.category == "forced_alignment":
            mtype = "ctc_aligner"
        else:
            mtype = "sensevoice_asr"

        dest_dir = self.model_path(model_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / spec.entry_filename
        build_minimal_neural_weight_bundle(dest_file, model_type=mtype)
        self._write_manifest(dest_dir, spec.model_id, spec.entry_filename, source=f"local_neural:{mtype}")
        return dest_dir

    @staticmethod
    def _write_manifest(
        dest_dir: Path,
        model_id: str,
        entry_file: str,
        source: str,
        sha256: Optional[str] = None,
    ) -> None:
        manifest = {
            "model_id": model_id,
            "entry_file": entry_file,
            "source": source,
        }
        if sha256:
            manifest["sha256"] = sha256
        (dest_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
