use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use karaoke_audio::{
    compute_mel_spectrogram as rust_mel_spec, compute_rms_envelope as rust_rms_env,
    compute_waveform_peaks as rust_waveform_peaks, detect_beats_and_bpm as rust_detect_beats,
    extend_sung_vowel_tails as rust_tail_extend, time_stretch_wsola as rust_time_stretch,
    TokenSpan,
};
use karaoke_core::{ProjectDatabase, SongProject, SubCurveSegment, MAX_SUBTITLE_TRACKS};
use karaoke_exporter::{
    build_ffmpeg_args as rust_build_ffmpeg_args, compile_ass as rust_compile_ass,
    compile_elrc as rust_compile_elrc, compile_srt as rust_compile_srt,
    splice_rgba_band as rust_splice_rgba_band, ExportVideoMode, TargetPlatform,
};

fn core_err_to_py(e: karaoke_core::CoreError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Python wrapper over the SQLite WAL-backed `ProjectDatabase`.
#[pyclass(unsendable)]
pub struct PyProjectDatabase {
    inner: ProjectDatabase,
}

#[pymethods]
impl PyProjectDatabase {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let db = ProjectDatabase::open(path).map_err(core_err_to_py)?;
        Ok(Self { inner: db })
    }

    #[pyo3(signature = (project_json, action_name="save", push_undo=true))]
    fn save_project(&mut self, project_json: &str, action_name: &str, push_undo: bool) -> PyResult<()> {
        let proj: SongProject =
            serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .save_project(&proj, action_name, push_undo)
            .map_err(core_err_to_py)
    }

    fn load_project(&self) -> PyResult<String> {
        let proj = self.inner.load_project().map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn update_token_timing(
        &mut self,
        line_id: &str,
        token_id: &str,
        start_ms: u64,
        end_ms: u64,
    ) -> PyResult<String> {
        let proj = self
            .inner
            .update_token_timing(line_id, token_id, start_ms, end_ms)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn legato_drag_boundary(
        &mut self,
        line_id: &str,
        left_token_id: &str,
        right_token_id: &str,
        new_boundary_ms: u64,
    ) -> PyResult<String> {
        let proj = self
            .inner
            .legato_drag_boundary(line_id, left_token_id, right_token_id, new_boundary_ms)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (line_id, token_id, split_ms, split_char_index=None))]
    fn split_token(
        &mut self,
        line_id: &str,
        token_id: &str,
        split_ms: u64,
        split_char_index: Option<usize>,
    ) -> PyResult<String> {
        let proj = self
            .inner
            .split_token(line_id, token_id, split_ms, split_char_index)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn merge_tokens(
        &mut self,
        line_id: &str,
        first_token_id: &str,
        second_token_id: &str,
    ) -> PyResult<String> {
        let proj = self
            .inner
            .merge_tokens(line_id, first_token_id, second_token_id)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn shift_line_timing(&mut self, line_id: &str, delta_ms: i64) -> PyResult<String> {
        let proj = self
            .inner
            .shift_line_timing(line_id, delta_ms)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn scale_line_timing(
        &mut self,
        line_id: &str,
        new_start_ms: u64,
        new_end_ms: u64,
    ) -> PyResult<String> {
        let proj = self
            .inner
            .scale_line_timing(line_id, new_start_ms, new_end_ms)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn update_token_sub_curves(
        &mut self,
        line_id: &str,
        token_id: &str,
        sub_curves_json: &str,
    ) -> PyResult<String> {
        let sub_curves: Vec<SubCurveSegment> =
            serde_json::from_str(sub_curves_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let proj = self
            .inner
            .update_token_sub_curves(line_id, token_id, sub_curves)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn mark_token_verified(&mut self, line_id: &str, token_id: &str) -> PyResult<String> {
        let proj = self
            .inner
            .mark_token_verified(line_id, token_id)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn apply_line_tap_timings(&mut self, line_id: &str, timings_json: &str) -> PyResult<String> {
        let timings: Vec<(String, u64, u64)> =
            serde_json::from_str(timings_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let proj = self
            .inner
            .apply_line_tap_timings(line_id, &timings)
            .map_err(core_err_to_py)?;
        serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn can_undo(&self) -> PyResult<bool> {
        self.inner.can_undo().map_err(core_err_to_py)
    }

    fn can_redo(&self) -> PyResult<bool> {
        self.inner.can_redo().map_err(core_err_to_py)
    }

    fn undo(&mut self) -> PyResult<Option<String>> {
        match self.inner.undo().map_err(core_err_to_py)? {
            Some(p) => Ok(Some(
                serde_json::to_string(&p).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    fn redo(&mut self) -> PyResult<Option<String>> {
        match self.inner.redo().map_err(core_err_to_py)? {
            Some(p) => Ok(Some(
                serde_json::to_string(&p).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }
}

#[pyfunction]
fn default_project_json() -> PyResult<String> {
    let proj = SongProject::default();
    serde_json::to_string(&proj).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn compute_waveform_peaks(samples: Vec<f32>, num_buckets: usize) -> Vec<(f32, f32, f32)> {
    rust_waveform_peaks(&samples, num_buckets)
        .into_iter()
        .map(|b| (b.min_peak, b.max_peak, b.rms))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (samples, sample_rate, frame_ms=10))]
fn compute_rms_envelope(samples: Vec<f32>, sample_rate: u32, frame_ms: u32) -> Vec<f32> {
    rust_rms_env(&samples, sample_rate, frame_ms)
}

#[pyfunction]
#[pyo3(signature = (samples, sample_rate, n_fft=512, hop_length=160, n_mels=48))]
fn compute_mel_spectrogram(
    samples: Vec<f32>,
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
) -> (usize, usize, Vec<f32>) {
    rust_mel_spec(&samples, sample_rate, n_fft, hop_length, n_mels)
}

#[pyfunction]
#[pyo3(signature = (spans_json, vocal_rms_frames, frame_hop_ms=10, min_gap_ms=40, energy_threshold_ratio=0.22, max_extension_ms=3200))]
fn extend_sung_vowel_tails(
    spans_json: &str,
    vocal_rms_frames: Vec<f32>,
    frame_hop_ms: u32,
    min_gap_ms: u64,
    energy_threshold_ratio: f32,
    max_extension_ms: u64,
) -> PyResult<Vec<(u64, u64)>> {
    let spans: Vec<TokenSpan> =
        serde_json::from_str(spans_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rust_tail_extend(
        &spans,
        &vocal_rms_frames,
        frame_hop_ms,
        min_gap_ms,
        energy_threshold_ratio,
        max_extension_ms,
    ))
}

#[pyfunction]
fn compile_ass(project_json: &str) -> PyResult<String> {
    let proj: SongProject =
        serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rust_compile_ass(&proj))
}

#[pyfunction]
fn compile_srt(project_json: &str) -> PyResult<String> {
    let proj: SongProject =
        serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rust_compile_srt(&proj))
}

#[pyfunction]
fn compile_elrc(project_json: &str) -> PyResult<String> {
    let proj: SongProject =
        serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rust_compile_elrc(&proj))
}

#[pyfunction]
fn build_ffmpeg_export_args(
    platform_str: &str,
    mode_json: &str,
    width: u32,
    height: u32,
    fps: f64,
    has_nvenc: bool,
    has_videotoolbox: bool,
) -> PyResult<Vec<String>> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(PyValueError::new_err("Frame rate must be finite and positive"));
    }
    let platform = match platform_str {
        "macos_apple_silicon" => TargetPlatform::MacOSAppleSilicon,
        "windows_nvidia" => TargetPlatform::WindowsNvidia,
        "windows_cpu" => TargetPlatform::WindowsCpu,
        _ => TargetPlatform::LinuxCpu,
    };
    let mode: ExportVideoMode =
        serde_json::from_str(mode_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rust_build_ffmpeg_args(
        platform,
        &mode,
        width,
        height,
        fps,
        has_nvenc,
        has_videotoolbox,
    ))
}

#[pyfunction]
fn detect_beats_and_bpm(samples: Vec<f32>, sample_rate: u32) -> (f32, Vec<u64>) {
    rust_detect_beats(&samples, sample_rate)
}

#[pyfunction]
fn time_stretch_wsola(samples: Vec<f32>, sample_rate: u32, rate: f32) -> Vec<f32> {
    rust_time_stretch(&samples, sample_rate, rate)
}

#[pyfunction]
fn splice_rgba_band<'py>(
    py: Python<'py>,
    total_width: u32,
    total_height: u32,
    band_y: u32,
    band_rgba: &[u8],
) -> Bound<'py, PyBytes> {
    let frame = rust_splice_rgba_band(total_width, total_height, band_y, band_rgba);
    PyBytes::new(py, &frame)
}

#[pymodule]
fn karaoke_pybridge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_SUBTITLE_TRACKS", MAX_SUBTITLE_TRACKS)?;
    m.add_class::<PyProjectDatabase>()?;
    m.add_function(wrap_pyfunction!(default_project_json, m)?)?;
    m.add_function(wrap_pyfunction!(compute_waveform_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rms_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(compute_mel_spectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(extend_sung_vowel_tails, m)?)?;
    m.add_function(wrap_pyfunction!(detect_beats_and_bpm, m)?)?;
    m.add_function(wrap_pyfunction!(time_stretch_wsola, m)?)?;
    m.add_function(wrap_pyfunction!(splice_rgba_band, m)?)?;
    m.add_function(wrap_pyfunction!(compile_ass, m)?)?;
    m.add_function(wrap_pyfunction!(compile_srt, m)?)?;
    m.add_function(wrap_pyfunction!(compile_elrc, m)?)?;
    m.add_function(wrap_pyfunction!(build_ffmpeg_export_args, m)?)?;
    Ok(())
}
