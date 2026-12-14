use std::f32::consts::PI;

/// Pitch-preserving WSOLA (Waveform Similarity Overlap-Add) time-stretcher.
/// `rate < 1.0` slows playback down (e.g., `0.5` = half speed / 2x duration) without lowering pitch.
pub fn time_stretch_wsola(samples: &[f32], sample_rate: u32, rate: f32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let clamped_rate = rate.clamp(0.25, 2.0);
    if (clamped_rate - 1.0).abs() < 1e-3 {
        return samples.to_vec();
    }

    let mut win_len = ((sample_rate as f32 * 0.030).round() as usize).max(64);
    if win_len % 2 != 0 {
        win_len += 1;
    }
    let syn_hop = win_len / 2;
    let ana_hop_f = (syn_hop as f64) * (clamped_rate as f64);
    let tolerance = ((sample_rate as f32 * 0.008).round() as isize).max(16);

    // Periodic Hann window with 50% overlap sums to 1.0 everywhere.
    let hann: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win_len as f32).cos()))
        .collect();

    let est_out_len = ((samples.len() as f64) / (clamped_rate as f64)).ceil() as usize + win_len;
    let mut output = vec![0.0f32; est_out_len];

    // Copy initial window directly
    let init_copy = win_len.min(samples.len());
    for i in 0..init_copy {
        output[i] = samples[i] * hann[i];
    }

    let mut out_pos = syn_hop;
    let mut ana_pos_f = ana_hop_f;

    while (ana_pos_f as usize) + win_len <= samples.len() && out_pos + win_len <= output.len() {
        let nom_ana = ana_pos_f.round() as isize;
        let max_start = (samples.len() - win_len) as isize;

        let mut best_ana = nom_ana.clamp(0, max_start) as usize;
        let mut best_corr = f64::NEG_INFINITY;

        // Cross-correlate overlap region `syn_hop` against current output tail
        for delta in -tolerance..=tolerance {
            let cand = nom_ana + delta;
            if cand < 0 || cand > max_start {
                continue;
            }
            let cand_u = cand as usize;
            let mut dot = 0.0f64;
            let mut norm_cand = 1e-9f64;
            for k in 0..syn_hop {
                let s_out = output[out_pos + k] as f64;
                let s_in = (samples[cand_u + k] * hann[k]) as f64;
                dot += s_out * s_in;
                norm_cand += s_in * s_in;
            }
            let score = dot / norm_cand.sqrt();
            if score > best_corr {
                best_corr = score;
                best_ana = cand_u;
            }
        }

        for k in 0..win_len {
            output[out_pos + k] += samples[best_ana + k] * hann[k];
        }

        out_pos += syn_hop;
        ana_pos_f += ana_hop_f;
    }

    let final_len = (out_pos + syn_hop).min(output.len());
    output.truncate(final_len);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wsola_half_speed_preserves_pitch_and_doubles_duration() {
        let sr = 16000u32;
        let freq = 440.0f32;
        let n = sr as usize; // 1.0 second
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * freq * (i as f32 / sr as f32)).sin())
            .collect();

        let stretched = time_stretch_wsola(&samples, sr, 0.5);
        // Should be approximately 2.0 seconds (~32000 samples)
        assert!(
            stretched.len() >= 28000 && stretched.len() <= 34000,
            "Unexpected stretched length: {}",
            stretched.len()
        );

        // Estimate dominant zero-crossing frequency in middle segment -> should stay ~440 Hz
        let slice = &stretched[8000..16000];
        let mut crossings = 0usize;
        for w in slice.windows(2) {
            if w[0] < 0.0 && w[1] >= 0.0 {
                crossings += 1;
            }
        }
        let est_hz = crossings as f32 / (slice.len() as f32 / sr as f32);
        assert!(
            (est_hz - freq).abs() <= 25.0,
            "Expected pitch ~{freq} Hz, got {est_hz} Hz"
        );
    }
}
