pub mod beat;
pub mod stretch;
pub mod tail_extend;
pub mod waveform;

pub use beat::detect_beats_and_bpm;
pub use stretch::time_stretch_wsola;
pub use tail_extend::{extend_sung_vowel_tails, TokenSpan};
pub use waveform::{
    compute_mel_spectrogram, compute_rms_envelope, compute_waveform_peaks, WaveformBucket,
};
