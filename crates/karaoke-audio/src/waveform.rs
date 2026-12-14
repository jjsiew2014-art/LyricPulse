use std::f32::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};

/// Downsampled waveform bucket for fast multi-zoom timeline rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaveformBucket {
    pub min_peak: f32,
    pub max_peak: f32,
    pub rms: f32,
}

/// Computes `num_buckets` min/max/RMS buckets over mono PCM samples.
pub fn compute_waveform_peaks(samples: &[f32], num_buckets: usize) -> Vec<WaveformBucket> {
    if samples.is_empty() || num_buckets == 0 {
        return Vec::new();
    }

    let buckets = num_buckets.min(samples.len());
    let mut out = Vec::with_capacity(buckets);
    let len = samples.len();

    for b in 0..buckets {
        let start = (b * len) / buckets;
        let end = (((b + 1) * len) / buckets).max(start + 1).min(len);
        let slice = &samples[start..end];

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum_sq = 0.0f64;

        for &s in slice {
            if s < min_v {
                min_v = s;
            }
            if s > max_v {
                max_v = s;
            }
            sum_sq += (s as f64) * (s as f64);
        }

        let rms = (sum_sq / (slice.len() as f64)).sqrt() as f32;
        out.push(WaveformBucket {
            min_peak: min_v,
            max_peak: max_v,
            rms,
        });
    }

    out
}

/// Computes a frame-by-frame RMS energy envelope at `frame_ms` hop resolution.
pub fn compute_rms_envelope(samples: &[f32], sample_rate: u32, frame_ms: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 || frame_ms == 0 {
        return Vec::new();
    }

    let hop_samples = ((sample_rate as u64 * frame_ms as u64) / 1000).max(1) as usize;
    let win_samples = (hop_samples * 2).max(hop_samples);
    let mut envelope = Vec::with_capacity(samples.len().div_ceil(hop_samples));

    let mut idx = 0usize;
    while idx < samples.len() {
        let end = (idx + win_samples).min(samples.len());
        let slice = &samples[idx..end];
        let sum_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sum_sq / (slice.len() as f64)).sqrt() as f32;
        envelope.push(rms);
        idx += hop_samples;
    }

    envelope
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Computes a normalized log-Mel spectrogram `(num_frames, n_mels, flattened_data)` in `[0.0, 1.0]`.
pub fn compute_mel_spectrogram(
    samples: &[f32],
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
) -> (usize, usize, Vec<f32>) {
    if samples.len() < n_fft || sample_rate == 0 || n_fft < 16 || hop_length == 0 || n_mels == 0 {
        return (0, n_mels, Vec::new());
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let n_bins = n_fft / 2 + 1;

    // Precompute Hann window
    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (n_fft - 1) as f32).cos()))
        .collect();

    // Build Mel filterbank weights
    let f_min = 60.0f32;
    let f_max = (sample_rate as f32 * 0.5).min(8000.0);
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_points: Vec<f32> = (0..=(n_mels + 1))
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * (i as f32) / ((n_mels + 1) as f32)))
        .collect();
    let bin_points: Vec<f32> = mel_points
        .iter()
        .map(|&hz| ((n_fft as f32 + 1.0) * hz / sample_rate as f32).floor())
        .collect();

    let mut filterbank = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let left = bin_points[m];
        let center = bin_points[m + 1];
        let right = bin_points[m + 2];
        for k in 0..n_bins {
            let kf = k as f32;
            if kf >= left && kf <= center && center > left {
                filterbank[m][k] = (kf - left) / (center - left);
            } else if kf > center && kf <= right && right > center {
                filterbank[m][k] = (right - kf) / (right - center);
            }
        }
    }

    let num_frames = (samples.len() - n_fft) / hop_length + 1;
    let mut flat = Vec::with_capacity(num_frames * n_mels);
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
    let mut power = vec![0.0f32; n_bins];

    let mut global_min = f32::INFINITY;
    let mut global_max = f32::NEG_INFINITY;

    for frame_idx in 0..num_frames {
        let offset = frame_idx * hop_length;
        for i in 0..n_fft {
            buf[i] = Complex::new(samples[offset + i] * hann[i], 0.0);
        }
        fft.process(&mut buf);

        for k in 0..n_bins {
            let norm_sq = buf[k].norm_sqr() / (n_fft as f32);
            power[k] = norm_sq;
        }

        for m in 0..n_mels {
            let mut mel_e = 0.0f32;
            let weights = &filterbank[m];
            for k in 0..n_bins {
                mel_e += weights[k] * power[k];
            }
            let log_val = (mel_e + 1e-6).ln();
            if log_val < global_min {
                global_min = log_val;
            }
            if log_val > global_max {
                global_max = log_val;
            }
            flat.push(log_val);
        }
    }

    let span = (global_max - global_min).max(1e-5);
    for v in &mut flat {
        *v = ((*v - global_min) / span).clamp(0.0, 1.0);
    }

    (num_frames, n_mels, flat)
}
