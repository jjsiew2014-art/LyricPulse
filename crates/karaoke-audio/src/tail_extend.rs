use serde::{Deserialize, Serialize};

/// Lightweight token timing span passed to the singing vowel tail-extension algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TokenSpan {
    pub start_ms: u64,
    pub end_ms: u64,
    pub confidence: f32,
}

/// Extends sustained sung vowel tails (`end_ms`) using the isolated vocal RMS envelope.
///
/// Speech forced-aligners frequently clip sung syllables after ~250ms while the vocalist
/// continues holding a note or vibrato. This routine inspects the vocal stem RMS curve
/// after `token.end_ms` and stretches the tail up to the breath/silence drop or the next token.
pub fn extend_sung_vowel_tails(
    tokens: &[TokenSpan],
    vocal_rms_frames: &[f32],
    frame_hop_ms: u32,
    min_gap_ms: u64,
    energy_threshold_ratio: f32,
    max_extension_ms: u64,
) -> Vec<(u64, u64)> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if vocal_rms_frames.is_empty() || frame_hop_ms == 0 {
        return tokens.iter().map(|t| (t.start_ms, t.end_ms)).collect();
    }

    let hop = frame_hop_ms as u64;
    let total_audio_ms = (vocal_rms_frames.len() as u64) * hop;

    // Estimate background vocal-stem noise floor from 15th percentile RMS.
    let mut sorted_rms = vocal_rms_frames.to_vec();
    sorted_rms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p15_idx = (sorted_rms.len() * 15) / 100;
    let noise_floor = sorted_rms[p15_idx].max(1e-4);

    let mut adjusted: Vec<(u64, u64)> = Vec::with_capacity(tokens.len());

    for (idx, tok) in tokens.iter().enumerate() {
        let start_ms = tok.start_ms;
        let orig_end_ms = tok.end_ms.max(start_ms + 30);

        let next_limit = if idx + 1 < tokens.len() {
            tokens[idx + 1].start_ms.saturating_sub(min_gap_ms)
        } else {
            total_audio_ms
        };
        let search_limit_ms = next_limit
            .min(orig_end_ms.saturating_add(max_extension_ms))
            .max(orig_end_ms);

        // Compute peak vocal RMS within the initial aligned syllable body.
        let s_frame = ((start_ms / hop) as usize).min(vocal_rms_frames.len() - 1);
        let e_frame = ((orig_end_ms / hop) as usize).min(vocal_rms_frames.len());
        let mut token_peak = noise_floor;
        for &val in &vocal_rms_frames[s_frame..e_frame.max(s_frame + 1)] {
            if val > token_peak {
                token_peak = val;
            }
        }

        let active_threshold = (token_peak * energy_threshold_ratio).max(noise_floor * 2.4);

        let mut extended_end_ms = orig_end_ms;
        let start_search_frame = ((orig_end_ms / hop) as usize).min(vocal_rms_frames.len());
        let end_search_frame = ((search_limit_ms / hop) as usize).min(vocal_rms_frames.len());

        // Allow up to 2 frames (~20ms) of brief dip for vibrato amplitude modulation.
        let mut consecutive_dips = 0u32;
        for f_idx in start_search_frame..end_search_frame {
            let rms = vocal_rms_frames[f_idx];
            if rms >= active_threshold {
                consecutive_dips = 0;
                extended_end_ms = (((f_idx + 1) as u64) * hop).min(search_limit_ms);
            } else {
                consecutive_dips += 1;
                if consecutive_dips > 2 {
                    break;
                }
            }
        }

        // Enforce strict monotonic ordering against previous token.
        let clamped_start = if let Some(&(_, prev_end)) = adjusted.last() {
            start_ms.max(prev_end)
        } else {
            start_ms
        };
        let clamped_end = extended_end_ms.max(clamped_start + 30);
        adjusted.push((clamped_start, clamped_end));
    }

    adjusted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extend_sustained_vowel() {
        // 300 frames at 10ms = 3000ms. Vocal holds from 200ms to 1800ms.
        let mut rms = vec![0.001f32; 300];
        for f in 20..180 {
            rms[f] = 0.25;
        }
        let spans = vec![
            TokenSpan {
                start_ms: 200,
                end_ms: 450,
                confidence: 0.9,
            },
            TokenSpan {
                start_ms: 2100,
                end_ms: 2400,
                confidence: 0.9,
            },
        ];

        let out = extend_sung_vowel_tails(&spans, &rms, 10, 40, 0.22, 3500);
        assert!(out[0].1 >= 1750 && out[0].1 <= 1850, "got {:?}", out[0]);
        assert_eq!(out[1], (2100, 2400));
    }
}
