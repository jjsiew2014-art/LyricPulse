use serde::{Deserialize, Serialize};

/// Target execution platform detected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetPlatform {
    MacOSAppleSilicon,
    WindowsNvidia,
    WindowsCpu,
    LinuxCpu,
}

/// Audio stream descriptor for multi-track aligned export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportAudioStream {
    pub path: String,
    pub title: String,
    pub offset_ms: i64,
    #[serde(default)]
    pub offset_samples_44100: Option<i64>,
    pub volume: f32,
    pub invert_phase: bool,
}

impl Default for ExportAudioStream {
    fn default() -> Self {
        Self {
            path: String::new(),
            title: "Audio".to_string(),
            offset_ms: 0,
            offset_samples_44100: None,
            volume: 1.0,
            invert_phase: false,
        }
    }
}

/// Video export pipeline mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ExportVideoMode {
    /// Transparent alpha overlay video (.mov) using ProRes 4444.
    TransparentProResMov { output_path: String },
    /// Transparent alpha overlay video (.mov) using HEVC with Alpha (VideoToolbox hardware on macOS).
    TransparentHevcAlphaMov { output_path: String },
    /// Transparent alpha overlay video (.mov) using QuickTime Animation (qtrle argb).
    TransparentQtrleMov { output_path: String },
    /// Transparent alpha overlay video (.webm) using VP9 Alpha.
    TransparentWebmAlpha { output_path: String },
    /// Direct composite MV/image background + karaoke overlay + dual/multi switchable audio tracks (.mp4/.mkv).
    CompositeVideo {
        output_path: String,
        background_path: Option<String>,
        is_background_image: bool,
        original_audio_path: String,
        instrumental_audio_path: Option<String>,
        container: String,
        #[serde(default)]
        video_codec: Option<String>,
        #[serde(default)]
        instrumental_offset_ms: i64,
        #[serde(default)]
        audio_streams: Vec<ExportAudioStream>,
    },
}

fn push_rawvideo_pipe_input(args: &mut Vec<String>, size: &str, fps_s: &str) {
    args.extend(
        [
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", size, "-r", fps_s, "-i", "pipe:0",
        ]
        .into_iter()
        .map(String::from),
    );
}

/// Splices a horizontal dirty RGBA band (`band_rgba`) starting at scanline `band_y`
/// into a zeroed transparent `width x height` RGBA frame buffer (`width * height * 4` bytes).
pub fn splice_rgba_band(width: u32, height: u32, band_y: u32, band_rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize).saturating_mul(4);
    let total_bytes = row_bytes.saturating_mul(height as usize);
    let mut frame = vec![0u8; total_bytes];
    if row_bytes == 0 || band_y >= height || band_rgba.is_empty() {
        return frame;
    }
    let start_byte = (band_y as usize).saturating_mul(row_bytes);
    let max_copy = total_bytes.saturating_sub(start_byte).min(band_rgba.len());
    frame[start_byte..start_byte + max_copy].copy_from_slice(&band_rgba[..max_copy]);
    frame
}

#[cfg(test)]
mod fractional_frame_rate_tests {
    use super::*;

    #[test]
    fn exact_ntsc_and_high_frame_rate_pipe_arguments() {
        let mode = ExportVideoMode::TransparentQtrleMov { output_path: "out.mov".into() };
        for (fps, expected) in [(23.976, "24000/1001"), (29.97, "30000/1001"),
                                (59.94, "60000/1001"), (120.0, "120"), (60.0, "60")] {
            let args = build_ffmpeg_args(TargetPlatform::WindowsCpu, &mode, 64, 32, fps, false, false);
            let pos = args.iter().position(|arg| arg == "-r").unwrap();
            assert_eq!(args[pos + 1], expected);
        }
    }
}

/// Builds platform-aware FFmpeg CLI arguments reading raw RGBA frames from `pipe:0`.
pub fn build_ffmpeg_args(
    platform: TargetPlatform,
    mode: &ExportVideoMode,
    width: u32,
    height: u32,
    fps: impl Into<f64>,
    has_nvenc: bool,
    has_videotoolbox: bool,
) -> Vec<String> {
    let mut args = vec!["-y".to_string(), "-hide_banner".to_string(), "-loglevel".to_string(), "error".to_string()];
    let size = format!("{width}x{height}");
    let fps = fps.into();
    let fps_s = if (fps - 23.976).abs() <= 0.0005 {
        "24000/1001".to_string()
    } else if (fps - 29.97).abs() <= 0.0005 {
        "30000/1001".to_string()
    } else if (fps - 59.94).abs() <= 0.0005 {
        "60000/1001".to_string()
    } else {
        fps.to_string()
    };

    match mode {
        ExportVideoMode::TransparentProResMov { output_path } => {
            push_rawvideo_pipe_input(&mut args, &size, &fps_s);

            if platform == TargetPlatform::MacOSAppleSilicon && has_videotoolbox {
                args.extend([
                    "-c:v", "prores_videotoolbox",
                    "-profile:v", "4444",
                    "-pix_fmt", "bgra",
                    "-allow_sw", "1",
                    output_path.as_str(),
                ].into_iter().map(String::from));
            } else {
                args.extend([
                    "-c:v", "prores_ks",
                    "-profile:v", "4444",
                    "-pix_fmt", "yuva444p10le",
                    output_path.as_str(),
                ].into_iter().map(String::from));
            }
        }
        ExportVideoMode::TransparentHevcAlphaMov { output_path } => {
            push_rawvideo_pipe_input(&mut args, &size, &fps_s);
            if platform == TargetPlatform::MacOSAppleSilicon && has_videotoolbox {
                args.extend([
                    "-c:v", "hevc_videotoolbox",
                    "-alpha_quality", "0.75",
                    "-tag:v", "hvc1",
                    "-allow_sw", "1",
                    output_path.as_str(),
                ].into_iter().map(String::from));
            } else {
                args.extend([
                    "-c:v", "prores_ks",
                    "-profile:v", "4444",
                    "-pix_fmt", "yuva444p10le",
                    output_path.as_str(),
                ].into_iter().map(String::from));
            }
        }
        ExportVideoMode::TransparentQtrleMov { output_path } => {
            push_rawvideo_pipe_input(&mut args, &size, &fps_s);
            args.extend([
                "-c:v", "qtrle",
                "-pix_fmt", "argb",
                output_path.as_str(),
            ].into_iter().map(String::from));
        }
        ExportVideoMode::TransparentWebmAlpha { output_path } => {
            push_rawvideo_pipe_input(&mut args, &size, &fps_s);
            args.extend([
                "-c:v", "libvpx-vp9",
                "-pix_fmt", "yuva420p",
                "-b:v", "0",
                "-crf", "24",
                "-auto-alt-ref", "0",
                output_path.as_str(),
            ].into_iter().map(String::from));
        }
        ExportVideoMode::CompositeVideo {
            output_path,
            background_path,
            is_background_image,
            original_audio_path,
            instrumental_audio_path,
            container,
            video_codec,
            instrumental_offset_ms,
            audio_streams,
        } => {
            // Input 0: Background image, MV video, or dark gradient color canvas
            match background_path {
                Some(bg) if *is_background_image => {
                    args.extend([
                        "-loop", "1",
                        "-r", &fps_s,
                        "-i", bg.as_str(),
                    ].into_iter().map(String::from));
                }
                Some(bg) => {
                    args.extend([
                        "-stream_loop", "-1",
                        "-i", bg.as_str(),
                    ].into_iter().map(String::from));
                }
                None => {
                    let lavfi = format!("color=c=#0B1120:s={size}:r={fps_s}");
                    args.extend(["-f".to_string(), "lavfi".to_string(), "-i".to_string(), lavfi]);
                }
            }

            // Input 1: Raw RGBA karaoke overlay stream
            push_rawvideo_pipe_input(&mut args, &size, &fps_s);

            let mut effective_streams: Vec<ExportAudioStream> = if !audio_streams.is_empty() {
                audio_streams
                    .iter()
                    .filter(|s| !s.path.trim().is_empty())
                    .cloned()
                    .collect()
            } else {
                let mut v = vec![ExportAudioStream {
                    path: original_audio_path.clone(),
                    title: "Original".to_string(),
                    offset_ms: 0,
                    offset_samples_44100: None,
                    volume: 1.0,
                    invert_phase: false,
                }];
                if let Some(inst_path) = instrumental_audio_path {
                    if !inst_path.trim().is_empty() {
                        v.push(ExportAudioStream {
                            path: inst_path.clone(),
                            title: "Instrumental".to_string(),
                            offset_ms: *instrumental_offset_ms,
                            offset_samples_44100: None,
                            volume: 1.0,
                            invert_phase: false,
                        });
                    }
                }
                v
            };
            if effective_streams.is_empty() && !original_audio_path.trim().is_empty() {
                effective_streams.push(ExportAudioStream {
                    path: original_audio_path.clone(),
                    title: "Original".to_string(),
                    offset_ms: 0,
                    offset_samples_44100: None,
                    volume: 1.0,
                    invert_phase: false,
                });
            }

            for st in &effective_streams {
                args.extend(["-i".to_string(), st.path.clone()]);
            }

            let mut fc_parts = vec![format!(
                "[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,format=rgba[bg];\
                 [bg][1:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
            )];
            let mut audio_maps: Vec<String> = Vec::new();
            let mut audio_meta: Vec<String> = Vec::new();

            for (idx, st) in effective_streams.iter().enumerate() {
                let input_idx = 2 + idx;
                let has_sample_offset = st.offset_samples_44100.map(|s| s != 0).unwrap_or(false);
                let needs_filter =
                    has_sample_offset || st.offset_ms != 0 || st.invert_phase || (st.volume - 1.0).abs() > 0.005;
                if needs_filter {
                    let mut chain: Vec<String> = vec!["aformat=channel_layouts=stereo".to_string()];
                    if let Some(samp) = st.offset_samples_44100.filter(|&s| s != 0) {
                        chain.push("aresample=44100".to_string());
                        if samp > 0 {
                            chain.push(format!("adelay={0}S|{0}S", samp));
                        } else {
                            chain.push(format!("atrim=start_sample={},asetpts=PTS-STARTPTS", -samp));
                        }
                    } else if st.offset_ms > 0 {
                        chain.push(format!("adelay={0}|{0}", st.offset_ms));
                    } else if st.offset_ms < 0 {
                        let start_sec = (-st.offset_ms as f64) / 1000.0;
                        chain.push(format!("atrim=start={start_sec:.6},asetpts=PTS-STARTPTS"));
                    }
                    if st.invert_phase {
                        chain.push("aeval=-val(0)|-val(1)".to_string());
                    }
                    if (st.volume - 1.0).abs() > 0.005 {
                        let vol = st.volume.clamp(0.0, 4.0);
                        chain.push(format!("volume={vol:.4}"));
                    }
                    let label = format!("[aout{idx}]");
                    fc_parts.push(format!("[{input_idx}:a]{}{label}", chain.join(",")));
                    audio_maps.push("-map".to_string());
                    audio_maps.push(label);
                } else {
                    audio_maps.push("-map".to_string());
                    audio_maps.push(format!("{input_idx}:a"));
                }
                let title = if st.title.trim().is_empty() {
                    format!("Track {}", idx + 1)
                } else {
                    st.title.trim().to_string()
                };
                audio_meta.push(format!("-metadata:s:a:{idx}"));
                audio_meta.push(format!("title={title}"));
            }

            let filter_complex = fc_parts.join(";");
            args.extend([
                "-filter_complex".to_string(),
                filter_complex,
                "-map".to_string(),
                "[vout]".to_string(),
            ]);
            args.extend(audio_maps);
            args.extend(audio_meta);

            let is_webm = container.eq_ignore_ascii_case("webm");
            let use_hevc = video_codec
                .as_deref()
                .map(|v| v.eq_ignore_ascii_case("hevc") || v.eq_ignore_ascii_case("h265"))
                .unwrap_or(false);

            // Hardware-accelerated H.264 / HEVC / WebM VP9 video encoder selection
            if is_webm {
                args.extend([
                    "-c:v", "libvpx-vp9",
                    "-b:v", "0",
                    "-crf", "24",
                    "-pix_fmt", "yuv420p",
                ].into_iter().map(String::from));
            } else if use_hevc {
                if platform == TargetPlatform::MacOSAppleSilicon && has_videotoolbox {
                    args.extend([
                        "-c:v", "hevc_videotoolbox",
                        "-b:v", "10M",
                        "-tag:v", "hvc1",
                        "-allow_sw", "1",
                    ].into_iter().map(String::from));
                } else if platform == TargetPlatform::WindowsNvidia && has_nvenc {
                    args.extend([
                        "-c:v", "hevc_nvenc",
                        "-preset", "p4",
                        "-cq", "22",
                    ].into_iter().map(String::from));
                } else {
                    args.extend([
                        "-c:v", "libx265",
                        "-preset", "fast",
                        "-crf", "22",
                    ].into_iter().map(String::from));
                }
            } else if platform == TargetPlatform::MacOSAppleSilicon && has_videotoolbox {
                args.extend([
                    "-c:v", "h264_videotoolbox",
                    "-b:v", "12M",
                    "-allow_sw", "1",
                ].into_iter().map(String::from));
            } else if platform == TargetPlatform::WindowsNvidia && has_nvenc {
                args.extend([
                    "-c:v", "h264_nvenc",
                    "-preset", "p4",
                    "-cq", "20",
                ].into_iter().map(String::from));
            } else {
                args.extend([
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "18",
                ].into_iter().map(String::from));
            }

            if is_webm {
                args.extend(["-c:a".to_string(), "libopus".to_string(), "-b:a".to_string(), "192k".to_string()]);
            } else {
                args.extend(["-c:a".to_string(), "aac".to_string(), "-b:a".to_string(), "256k".to_string()]);
            }
            args.push("-shortest".to_string());
            if container.eq_ignore_ascii_case("mp4") || container.eq_ignore_ascii_case("mov") {
                args.extend(["-movflags".to_string(), "+faststart".to_string()]);
            }
            args.push(output_path.clone());
        }
    }

    args
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffmpeg_args_macos_and_windows_cuda() {
        let mac_prores = build_ffmpeg_args(
            TargetPlatform::MacOSAppleSilicon,
            &ExportVideoMode::TransparentProResMov {
                output_path: "out.mov".to_string(),
            },
            1920,
            1080,
            60,
            false,
            true,
        );
        assert!(mac_prores.contains(&"prores_videotoolbox".to_string()));

        let win_comp = build_ffmpeg_args(
            TargetPlatform::WindowsNvidia,
            &ExportVideoMode::CompositeVideo {
                output_path: "out.mp4".to_string(),
                background_path: Some("bg.png".to_string()),
                is_background_image: true,
                original_audio_path: "orig.wav".to_string(),
                instrumental_audio_path: Some("inst.wav".to_string()),
                container: "mp4".to_string(),
                video_codec: None,
                instrumental_offset_ms: 0,
                audio_streams: Vec::new(),
            },
            1920,
            1080,
            60,
            true,
            false,
        );
        assert!(win_comp.contains(&"h264_nvenc".to_string()));
        assert!(win_comp.contains(&"title=Instrumental".to_string()));
    }

    #[test]
    fn test_ffmpeg_hevc_qtrle_and_band_splice() {
        let mac_hevc = build_ffmpeg_args(
            TargetPlatform::MacOSAppleSilicon,
            &ExportVideoMode::TransparentHevcAlphaMov {
                output_path: "alpha.mov".to_string(),
            },
            1920,
            1080,
            60,
            false,
            true,
        );
        assert!(mac_hevc.contains(&"hevc_videotoolbox".to_string()));
        assert!(mac_hevc.contains(&"0.75".to_string()));

        let win_qtrle = build_ffmpeg_args(
            TargetPlatform::WindowsCpu,
            &ExportVideoMode::TransparentQtrleMov {
                output_path: "alpha_qtrle.mov".to_string(),
            },
            1280,
            720,
            30,
            false,
            false,
        );
        assert!(win_qtrle.contains(&"qtrle".to_string()));

        let win_hevc_comp = build_ffmpeg_args(
            TargetPlatform::WindowsNvidia,
            &ExportVideoMode::CompositeVideo {
                output_path: "out.mkv".to_string(),
                background_path: None,
                is_background_image: false,
                original_audio_path: "orig.wav".to_string(),
                instrumental_audio_path: None,
                container: "mkv".to_string(),
                video_codec: Some("hevc".to_string()),
                instrumental_offset_ms: 0,
                audio_streams: Vec::new(),
            },
            1920,
            1080,
            60,
            true,
            false,
        );
        assert!(win_hevc_comp.contains(&"hevc_nvenc".to_string()));

        let band = vec![255u8; 4 * 4 * 2]; // 4x2 RGBA band
        let spliced = splice_rgba_band(4, 5, 2, &band);
        assert_eq!(spliced.len(), 4 * 5 * 4);
        assert_eq!(&spliced[0..4 * 2 * 4], &vec![0u8; 4 * 2 * 4]);
        assert_eq!(&spliced[4 * 2 * 4..4 * 4 * 4], &band[..]);
        assert_eq!(&spliced[4 * 4 * 4..], &vec![0u8; 4 * 4]);
    }

    #[test]
    fn test_ffmpeg_composite_mov_and_webm_burn_in() {
        let mac_mov = build_ffmpeg_args(
            TargetPlatform::MacOSAppleSilicon,
            &ExportVideoMode::CompositeVideo {
                output_path: "burn_in.mov".to_string(),
                background_path: Some("src.mkv".to_string()),
                is_background_image: false,
                original_audio_path: "orig.wav".to_string(),
                instrumental_audio_path: None,
                container: "mov".to_string(),
                video_codec: Some("h264".to_string()),
                instrumental_offset_ms: 0,
                audio_streams: Vec::new(),
            },
            1920,
            1080,
            60,
            false,
            true,
        );
        assert!(mac_mov.contains(&"h264_videotoolbox".to_string()));
        assert!(mac_mov.contains(&"+faststart".to_string()));

        let webm_args = build_ffmpeg_args(
            TargetPlatform::WindowsCpu,
            &ExportVideoMode::CompositeVideo {
                output_path: "burn_in.webm".to_string(),
                background_path: Some("src.mp4".to_string()),
                is_background_image: false,
                original_audio_path: "orig.wav".to_string(),
                instrumental_audio_path: None,
                container: "webm".to_string(),
                video_codec: Some("h264".to_string()),
                instrumental_offset_ms: 0,
                audio_streams: Vec::new(),
            },
            1280,
            720,
            30,
            false,
            false,
        );
        assert!(webm_args.contains(&"libvpx-vp9".to_string()));
        assert!(webm_args.contains(&"libopus".to_string()));
        assert!(!webm_args.contains(&"+faststart".to_string()));
    }

    #[test]
    fn test_ffmpeg_multitrack_offsets_phase_and_volume() {
        let args = build_ffmpeg_args(
            TargetPlatform::WindowsCpu,
            &ExportVideoMode::CompositeVideo {
                output_path: "multi.mp4".to_string(),
                background_path: None,
                is_background_image: false,
                original_audio_path: "master.wav".to_string(),
                instrumental_audio_path: None,
                container: "mp4".to_string(),
                video_codec: Some("h264".to_string()),
                instrumental_offset_ms: 0,
                audio_streams: vec![
                    ExportAudioStream {
                        path: "master.wav".to_string(),
                        title: "Original".to_string(),
                        offset_ms: 0,
                        offset_samples_44100: None,
                        volume: 1.0,
                        invert_phase: false,
                    },
                    ExportAudioStream {
                        path: "minus_one.wav".to_string(),
                        title: "Instrumental".to_string(),
                        offset_ms: 142,
                        offset_samples_44100: None,
                        volume: 0.85,
                        invert_phase: true,
                    },
                    ExportAudioStream {
                        path: "guide.wav".to_string(),
                        title: "Guide".to_string(),
                        offset_ms: -1500,
                        offset_samples_44100: None,
                        volume: 1.0,
                        invert_phase: false,
                    },
                ],
            },
            1920,
            1080,
            60,
            false,
            false,
        );
        let fc_idx = args.iter().position(|a| a == "-filter_complex").unwrap();
        let fc = &args[fc_idx + 1];
        assert!(fc.contains("adelay=142|142"), "fc={fc}");
        assert!(fc.contains("aeval=-val(0)|-val(1)"), "fc={fc}");
        assert!(fc.contains("volume=0.8500"), "fc={fc}");
        assert!(fc.contains("atrim=start=1.500000,asetpts=PTS-STARTPTS"), "fc={fc}");
        assert!(args.contains(&"title=Original".to_string()));
        assert!(args.contains(&"title=Instrumental".to_string()));
        assert!(args.contains(&"title=Guide".to_string()));
    }

    #[test]
    fn test_ffmpeg_sample_exact_offsets_44100() {
        let args = build_ffmpeg_args(
            TargetPlatform::WindowsCpu,
            &ExportVideoMode::CompositeVideo {
                output_path: "sample_exact.mp4".to_string(),
                background_path: None,
                is_background_image: false,
                original_audio_path: "master.wav".to_string(),
                instrumental_audio_path: None,
                container: "mp4".to_string(),
                video_codec: Some("h264".to_string()),
                instrumental_offset_ms: 0,
                audio_streams: vec![
                    ExportAudioStream {
                        path: "mmo.wav".to_string(),
                        title: "Instrumental".to_string(),
                        offset_ms: 3448,
                        offset_samples_44100: Some(152078),
                        volume: 1.0,
                        invert_phase: false,
                    },
                    ExportAudioStream {
                        path: "early.wav".to_string(),
                        title: "Guide".to_string(),
                        offset_ms: -23,
                        offset_samples_44100: Some(-1000),
                        volume: 1.0,
                        invert_phase: false,
                    },
                ],
            },
            1920,
            1080,
            60,
            false,
            false,
        );
        let fc_idx = args.iter().position(|a| a == "-filter_complex").unwrap();
        let fc = &args[fc_idx + 1];
        assert!(fc.contains("aresample=44100,adelay=152078S|152078S"), "fc={fc}");
        assert!(
            fc.contains("aresample=44100,atrim=start_sample=1000,asetpts=PTS-STARTPTS"),
            "fc={fc}"
        );
    }
}
