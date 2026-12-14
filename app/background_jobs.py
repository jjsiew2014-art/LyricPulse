"""Background task runners and atomic checkpoints, independent of desktop widgets."""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import uuid
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from ai_worker.process_utils import TaskCancelledError, check_cancel


def error_text(exc):
    return "\n".join([str(exc), *getattr(exc, "__notes__", [])])


def prepare_jobs(jobs):
    used = set()
    for job in jobs:
        job.setdefault("job_id", uuid.uuid4().hex)
        stem = job.get("output_stem") or Path(job["audio_path"]).stem or "song"
        stem = str(stem).replace("\\", "/").rsplit("/", 1)[-1].strip(" .") or "song"
        base, index = stem, 2
        while stem.casefold() in used:
            stem = f"{base}_{index}"
            index += 1
        used.add(stem.casefold())
        job["output_stem"] = stem
        job.setdefault("sync_state", "complete" if job.get("project") else "pending")
        job.setdefault("export_state", "pending")
        job.setdefault("lyrics_path", None)
        job.setdefault("avg_conf", "-")
        job.setdefault("flagged_count", "-")
        job.setdefault("revision", 0)
        job.setdefault("approved", "🟢" in str(job.get("status", "")) and job.get("flagged_count") == 0)
    return jobs


class BatchQueueStore:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def load(self):
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("jobs"), list):
            raise ValueError("Unsupported or corrupt batch queue checkpoint")
        jobs = data["jobs"]
        for job in jobs:
            if not isinstance(job, dict) or not isinstance(job.get("audio_path"), str):
                raise ValueError("Invalid batch queue item")
            for phase in ("sync_state", "export_state"):
                if job.get(phase) == "running":
                    job[phase] = "pending"
                    job["recovery_note"] = "Interrupted task; ready to resume"
            if job.get("export_state") == "complete" and not all(
                Path(p).exists() for p in job.get("outputs", [])
            ):
                job["export_state"] = "pending"
        return prepare_jobs(jobs)

    def save(self, jobs):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        with self.lock:
            try:
                with partial.open("w", encoding="utf-8", newline="\n") as stream:
                    json.dump({"version": 1, "jobs": jobs}, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(partial, self.path)
            finally:
                partial.unlink(missing_ok=True)


class CancellableWorker(QThread):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()
        self.requestInterruption()

    def is_cancelled(self):
        return self.cancel_event.is_set() or self.isInterruptionRequested()


class BatchWorker(CancellableWorker):
    job_updated = Signal(str, object)
    progress_changed = Signal(str, int, str)
    log_emitted = Signal(str)
    completed = Signal(object)

    def __init__(self, jobs, operation, processor, *, store=None, job_ids=None, parent=None):
        super().__init__(parent)
        self.jobs = prepare_jobs(copy.deepcopy(jobs))
        self.operation = operation
        self.processor = processor
        self.store = store
        self.job_ids = set(job_ids) if job_ids is not None else {j["job_id"] for j in self.jobs}
        self.summary = None
        self._checkpoint_error = ""

    def _checkpoint(self):
        if self.store is not None:
            try:
                self.store.save(self.jobs)
                self._checkpoint_error = ""
            except Exception as exc:
                self._checkpoint_error = str(exc)
                self.log_emitted.emit(f"[Batch checkpoint failed] {exc}")

    def _update(self, job, **patch):
        job.update(patch)
        self._checkpoint()
        self.job_updated.emit(job["job_id"], copy.deepcopy(patch))

    def run(self):
        phase = f"{self.operation}_state"
        summary = {"operation": self.operation, "completed": 0, "failed": 0,
                   "cancelled": 0, "outputs": [], "stopped": False}
        for job in self.jobs:
            if job["job_id"] not in self.job_ids:
                continue
            if self.is_cancelled():
                summary["stopped"] = True
                break
            self._update(job, **{phase: "running", "error": "", "progress": 0,
                                "attempts": int(job.get("attempts", 0)) + 1})
            last_progress = [0.0]
            def progress(pct, stage, current=job):
                current["progress"] = int(pct)
                current["stage"] = str(stage)
                now = time.monotonic()
                if int(pct) >= 100 or now - last_progress[0] >= 0.1:
                    last_progress[0] = now
                    self.progress_changed.emit(current["job_id"], int(pct), str(stage))
            try:
                result = self.processor(job, progress, self.is_cancelled)
                check_cancel(self.is_cancelled)
                patch = {phase: "complete", "error": "", "progress": 100}
                if self.operation == "sync":
                    patch.update(project=result, approved=False, export_state="pending", outputs=[])
                else:
                    patch["outputs"] = list(result)
                    patch["exported_revision"] = job.get("revision", 0)
                    summary["outputs"].extend(result)
                self._update(job, **patch)
                summary["completed"] += 1
            except TaskCancelledError:
                self._update(job, **{phase: "cancelled", "error": "Cancelled by user"})
                summary["cancelled"] += 1
                summary["stopped"] = True
                break
            except Exception as exc:
                self._update(job, **{phase: "failed", "error": error_text(exc)})
                summary["failed"] += 1
                self.log_emitted.emit(f"[Batch {self.operation} failed] {Path(job['audio_path']).name}: {error_text(exc)}")
                # Failure is per song; continue with the rest of the queue.
        summary["checkpoint_error"] = self._checkpoint_error
        self.summary = summary
        self.completed.emit(summary)


class VideoExportWorker(CancellableWorker):
    progress_changed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, project, mode, kwargs=None, *, exporter_factory=None, parent=None):
        super().__init__(parent)
        self.project, self.mode = copy.deepcopy(project), copy.deepcopy(mode)
        self.kwargs = copy.deepcopy(kwargs or {})
        self.exporter_factory = exporter_factory
        self.result = None
        self.error = None

    def run(self):
        try:
            check_cancel(self.is_cancelled)
            factory = self.exporter_factory
            if factory is None:
                from app.ui.karaoke_preview_widget import VideoRenderPipeline
                factory = VideoRenderPipeline
            exporter = factory()  # Dedicated renderer/cache owned by this thread.
            last_progress = [0.0]
            def progress(cur, total):
                now = time.monotonic()
                if cur >= total or now - last_progress[0] >= 0.1:
                    last_progress[0] = now
                    self.progress_changed.emit(cur, total)
            output = exporter.export_video(
                self.project, self.mode, progress_cb=progress,
                cancel_cb=self.is_cancelled, **self.kwargs,
            )
            check_cancel(self.is_cancelled)
            self.result = {"output": output, "stats": dict(exporter.last_export_stats)}
            self.completed.emit(self.result)
        except TaskCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error = error_text(exc)
            self.failed.emit(self.error)


class SyncProcessor:
    def __init__(self, models_dir, preset=None, cache_root=None):
        self.models_dir, self.preset = models_dir, copy.deepcopy(preset)
        self.cache_root = Path(cache_root)

    def __call__(self, job, progress, cancel):
        check_cancel(cancel)
        lyrics = Path(job["lyrics_path"]).read_text(encoding="utf-8-sig") if job.get("lyrics_path") else None
        from ai_worker.pipeline import KaraokeAIPipeline
        pipeline = KaraokeAIPipeline(models_dir=self.models_dir)
        return pipeline.process_song(
            audio_path=job["audio_path"], lyrics_text=lyrics,
            cache_dir=self.cache_root / job["job_id"], title=Path(job["audio_path"]).stem,
            style_preset_override=self.preset, use_sidecar=True,
            progress_cb=progress, cancel_cb=cancel,
        )


def atomic_write_text(path, content):
    path = Path(path)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


class BatchExportProcessor:
    def __init__(self, out_dir, fmt, duration_ms_override=None, audio_mode="dual"):
        self.out_dir, self.fmt = Path(out_dir), fmt
        self.duration = duration_ms_override
        self.audio_mode = audio_mode

    def __call__(self, job, progress, cancel):
        check_cancel(cancel)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        project, stem = job["project"], job["output_stem"]
        if self.fmt in ("ass", "ass_all"):
            import karaoke_pybridge
            from app.ass_export import compile_ass
            payload = json.dumps(project)
            files = [(self.out_dir / f"{stem}.ass", compile_ass(project))]
            if self.fmt == "ass_all":
                files += [(self.out_dir / f"{stem}.srt", karaoke_pybridge.compile_srt(payload)),
                          (self.out_dir / f"{stem}.lrc", karaoke_pybridge.compile_elrc(payload))]
            for target, content in files:
                check_cancel(cancel)
                atomic_write_text(target, content)
            return [str(target) for target, _ in files]
        from app.ui.karaoke_preview_widget import VideoRenderPipeline
        if self.fmt == "prores_mov":
            target = self.out_dir / f"{stem}_overlay.mov"
            mode = {"mode": "transparent_pro_res_mov", "output_path": str(target)}
        elif self.fmt == "composite_mp4":
            target = self.out_dir / f"{stem}_ktv.mp4"
            background = project.get("background_media_path")
            from ai_worker.media_io import is_image_file
            mode = {"mode": "composite_video", "output_path": str(target), "container": "mp4",
                    "video_codec": "h264", "background_path": background,
                    "is_background_image": is_image_file(background),
                    "original_audio_path": project.get("audio_path") or project.get("source_media_path"),
                    "instrumental_audio_path": project.get("instrumental_audio_path") if self.audio_mode != "orig" else None}
        else:
            raise ValueError(f"Unsupported batch export format: {self.fmt}")
        VideoRenderPipeline().export_video(
            project, mode, duration_ms_override=self.duration, cancel_cb=cancel,
            progress_cb=lambda cur, total: progress(int(cur * 100 / max(1, total)), "rendering"),
        )
        return [str(target)]
