/// Detects approximate tempo (BPM) and aligned beat-grid timestamps (ms) from mono PCM audio.
pub fn detect_beats_and_bpm(samples: &[f32], sample_rate: u32) -> (f32, Vec<u64>) {
    if samples.is_empty() || sample_rate == 0 {
        return (90.0, Vec::new());
    }

    let hop_ms: usize = 10;
    let hop_samples = ((sample_rate as usize) * hop_ms / 1000).max(1);
    let n_frames = samples.len() / hop_samples;
    if n_frames < 120 {
        return (90.0, Vec::new());
    }

    // 1. Frame RMS energy
    let mut rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f * hop_samples;
        let end = (start + hop_samples).min(samples.len());
        let slice = &samples[start..end];
        let sum_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
        rms.push((sum_sq / slice.len() as f64).sqrt() as f32);
    }

    // 2. Half-wave positive energy onset flux
    let mut flux = vec![0.0f32; n_frames];
    for f in 1..n_frames {
        let diff = rms[f] - rms[f - 1];
        if diff > 0.0 {
            flux[f] = diff;
        }
    }

    // Search BPM in [60, 180] -> lag in [33..=100] frames at 10ms/frame
    let lag_min = (60_000.0 / (180.0 * hop_ms as f32)).floor() as usize;
    let lag_max = ((60_000.0 / (60.0 * hop_ms as f32)).ceil() as usize).min(n_frames / 2);
    if lag_max <= lag_min {
        return (90.0, Vec::new());
    }

    let mut best_lag = lag_min;
    let mut best_score = f64::NEG_INFINITY;

    for lag in lag_min..=lag_max {
        let count = n_frames - lag;
        if count == 0 {
            continue;
        }
        let mut corr = 0.0f64;
        for t in 0..count {
            corr += (flux[t] as f64) * (flux[t + lag] as f64);
        }
        let mean_corr = corr / (count as f64);
        let bpm = 60_000.0 / ((lag * hop_ms) as f64);
        // Gentle tempo prior centered near 115 BPM to prefer fundamental beat over 2x sub-harmonic
        let prior = 1.0 - 0.12 * ((bpm - 115.0) / 60.0).powi(2);
        let score = mean_corr * prior;
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }

    if best_score <= 1e-12 {
        let default_period = 667u64;
        let dur_ms = (samples.len() as u64 * 1000) / (sample_rate as u64);
        let beats = (0..=dur_ms).step_by(default_period as usize).collect();
        return (90.0, beats);
    }

    let bpm = (60_000.0 / ((best_lag * hop_ms) as f32)).clamp(60.0, 180.0);

    // 3. Find strongest onset phase inside [0..best_lag)
    let mut best_phase = 0usize;
    let mut best_phase_energy = f64::NEG_INFINITY;
    for phase in 0..best_lag {
        let mut energy = 0.0f64;
        let mut idx = phase;
        while idx < n_frames {
            energy += flux[idx] as f64;
            idx += best_lag;
        }
        if energy > best_phase_energy {
            best_phase_energy = energy;
            best_phase = phase;
        }
    }

    let period_ms = (best_lag * hop_ms) as u64;
    let duration_ms = ((samples.len() as u64) * 1000) / (sample_rate as u64);
    let mut beats = Vec::new();
    let mut t_ms = (best_phase * hop_ms) as u64;
    while t_ms <= duration_ms {
        beats.push(t_ms);
        t_ms = t_ms.saturating_add(period_ms);
    }

    ((bpm * 10.0).round() / 10.0, beats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_detect_120_bpm_synthetic_pulse() {
        let sr = 16000u32;
        let dur_s = 6.0f32;
        let n = (sr as f32 * dur_s) as usize;
        let mut samples = vec![0.0f32; n];

        // 120 BPM = pulse every 500ms
        for beat_idx in 0..12 {
            let start = beat_idx * (sr as usize / 2);
            for k in 0..1200 {
                if start + k < n {
                    let env = (-((k as f32) / 300.0)).exp();
                    samples[start + k] = env * (2.0 * PI * 220.0 * (k as f32 / sr as f32)).sin();
                }
            }
        }

        let (bpm, beats) = detect_beats_and_bpm(&samples, sr);
        assert!(
            (bpm - 120.0).abs() <= 3.0,
            "Expected ~120 BPM, got {bpm}"
        );
        assert!(beats.len() >= 10, "Expected >=10 beats, got {}", beats.len());
    }
}
