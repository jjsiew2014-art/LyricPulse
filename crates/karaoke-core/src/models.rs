use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Singer role assignment for duet/multi-singer coloring and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SingerRole {
    #[default]
    Default,
    Male,
    Female,
    Chorus,
}

/// Confidence review state of an aligned token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TokenStatus {
    #[default]
    Verified,
    NeedsReview,
    LowConfidence,
}

/// Display layout mode for karaoke lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LayoutMode {
    #[default]
    DualAlternating,
    SingleLine,
    VerticalStack,
}

/// Intra-character melisma timing segment for variable-speed wipe on sustained notes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubCurveSegment {
    pub offset_ms: u64,
    pub duration_ms: u64,
    pub weight: f32,
}

/// Single character (CJK) or word (English/Malay) karaoke timing unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricToken {
    pub token_id: String,
    pub text: String,
    pub ruby: Option<String>,
    pub lang: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub confidence: f32,
    pub status: TokenStatus,
    pub review_reason: Option<String>,
    #[serde(default)]
    pub sub_curves: Vec<SubCurveSegment>,
}

impl LyricToken {
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// One lyric sentence/phrase containing aligned tokens and optional translation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricLine {
    pub line_id: String,
    #[serde(default)]
    pub role: SingerRole,
    #[serde(default = "default_layout_slot")]
    pub layout_slot: String,
    pub start_ms: u64,
    pub end_ms: u64,
    #[serde(default = "default_pre_roll_ms")]
    pub pre_roll_ms: u64,
    #[serde(default = "default_post_roll_ms")]
    pub post_roll_ms: u64,
    #[serde(default = "default_true")]
    pub countdown_dots: bool,
    pub translation_text: Option<String>,
    #[serde(default)]
    pub tokens: Vec<LyricToken>,
}

fn default_layout_slot() -> String {
    "auto".to_string()
}

fn default_pre_roll_ms() -> u64 {
    1200
}

fn default_post_roll_ms() -> u64 {
    450
}

fn default_true() -> bool {
    true
}

impl LyricLine {
    /// Recomputes line start/end boundaries from its child tokens when non-empty.
    pub fn recompute_bounds(&mut self) {
        if let (Some(first), Some(last)) = (self.tokens.first(), self.tokens.last()) {
            self.start_ms = first.start_ms;
            self.end_ms = last.end_ms;
        }
    }

    /// Reconstructs the exact displayed text of the line by concatenating tokens.
    pub fn exact_text(&self) -> String {
        self.tokens.iter().map(|t| t.text.as_str()).collect()
    }
}

/// Entrance or exit phase parameters for lyric line transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransitionPhaseStyle {
    pub enabled: bool,
    pub duration_ms: u32,
    pub effect_type: String,
    pub blur_strength: f32,
    pub blur_direction: String,
    pub letter_spacing_delta: f32,
    pub distance_px: f32,
    pub scale_pct: f32,
    pub easing: String,
}

impl Default for TransitionPhaseStyle {
    fn default() -> Self {
        Self {
            enabled: true,
            duration_ms: 350,
            effect_type: "fade".to_string(),
            blur_strength: 0.0,
            blur_direction: "horizontal".to_string(),
            letter_spacing_delta: 0.0,
            distance_px: 42.0,
            scale_pct: 85.0,
            easing: "ease_out_cubic".to_string(),
        }
    }
}

/// Complete lyric entrance/exit transition configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LyricTransitionStyle {
    pub enabled: bool,
    pub in_effect: TransitionPhaseStyle,
    pub out_effect: TransitionPhaseStyle,
    pub display_scope: String,
}

impl Default for LyricTransitionStyle {
    fn default() -> Self {
        Self {
            enabled: true,
            in_effect: TransitionPhaseStyle::default(),
            out_effect: TransitionPhaseStyle {
                effect_type: "same_as_in".to_string(),
                ..TransitionPhaseStyle::default()
            },
            display_scope: "all_lines".to_string(),
        }
    }
}

/// Intro / interlude countdown indicator configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntroIndicatorStyle {
    pub enabled: bool,
    pub duration_ms: u32,
    pub beat_sync: bool,
    pub show_on_new_paragraph: bool,
    pub paragraph_gap_threshold_ms: u64,
    pub indicator_type: String,
    pub countdown_mode: String,
    pub direction: String,
    pub offset_x: f32,
    pub offset_y: f32,
    pub gap_to_lyrics: f32,
    pub size: f32,
    pub bar_width: f32,
    pub count: u32,
    pub item_spacing: f32,
    pub align: String,
    pub front_back_ratio: f32,
    pub fill_color: String,
    pub stroke_color: String,
    pub overlay_fill_color: String,
    pub overlay_stroke_color: String,
    pub stroke_width: f32,
    pub shadow: bool,
    pub blink_enabled: bool,
    pub blink_count: u32,
    pub blink_duration_ratio: f32,
}

impl Default for IntroIndicatorStyle {
    fn default() -> Self {
        Self {
            enabled: true,
            duration_ms: 4000,
            beat_sync: true,
            show_on_new_paragraph: true,
            paragraph_gap_threshold_ms: 4000,
            indicator_type: "dots".to_string(),
            countdown_mode: "vanish".to_string(),
            direction: "rtl".to_string(),
            offset_x: 0.0,
            offset_y: 0.0,
            gap_to_lyrics: 14.0,
            size: 22.0,
            bar_width: 14.0,
            count: 4,
            item_spacing: 10.0,
            align: "left".to_string(),
            front_back_ratio: 1.0,
            fill_color: "#FACC15".to_string(),
            stroke_color: "#0F172A".to_string(),
            overlay_fill_color: "#2563EB".to_string(),
            overlay_stroke_color: "#FFFFFF".to_string(),
            stroke_width: 2.0,
            shadow: true,
            blink_enabled: false,
            blink_count: 3,
            blink_duration_ratio: 100.0,
        }
    }
}

/// Display scheme is independent of alignment romanization and token timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PhoneticScheme {
    #[default]
    Pinyin,
    Bopomofo,
    Jyutping,
}

/// Hanyu Pinyin / Taiwan Bopomofo / LSHK Jyutping sub-track styling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubyStyle {
    #[serde(default, alias = "phonetic_scheme")]
    pub scheme: PhoneticScheme,
    #[serde(default = "default_pinyin_tone_mode")]
    pub pinyin_tone_mode: String,
    #[serde(default = "default_bopomofo_layout")]
    pub bopomofo_layout: String,
    #[serde(default = "default_true")]
    pub jyutping_show_tones: bool,
    #[serde(default)]
    pub follow_main_font: bool,
    #[serde(default = "default_true")]
    pub anti_collision: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_main_color: Option<bool>,
    #[serde(default = "default_true")]
    pub follow_main_stroke: bool,
    #[serde(default)]
    pub sung_stroke_enabled: bool,
    #[serde(default = "default_ruby_unsung_color")]
    pub sung_stroke_color: String,
    #[serde(default = "default_ruby_shadow_depth")]
    pub shadow_depth: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub animate: bool,
    #[serde(default = "default_ruby_font_family")]
    pub font_family: String,
    #[serde(default = "default_ruby_font_size")]
    pub font_size: u32,
    #[serde(default = "default_true")]
    pub bold: bool,
    #[serde(default = "default_ruby_offset_y")]
    pub offset_y: f32,
    #[serde(default = "default_ruby_letter_spacing")]
    pub letter_spacing: f32,
    #[serde(default = "default_true")]
    pub follow_lyric_colors: bool,
    #[serde(default = "default_ruby_unsung_color")]
    pub unsung_color: String,
    #[serde(default = "default_ruby_sung_color")]
    pub sung_color: String,
    #[serde(default = "default_ruby_stroke_color")]
    pub stroke_color: String,
    #[serde(default = "default_ruby_stroke_width")]
    pub stroke_width: f32,
    #[serde(default = "default_true")]
    pub shadow: bool,
}

fn default_pinyin_tone_mode() -> String { "toned".to_string() }
fn default_bopomofo_layout() -> String { "horizontal_above".to_string() }
fn default_ruby_shadow_depth() -> f32 { 1.8 }
fn default_ruby_font_family() -> String {
    let family = if cfg!(target_os = "windows") { "Microsoft YaHei" }
    else if cfg!(target_os = "macos") { "PingFang SC" }
    else { "Noto Sans CJK SC" };
    family.to_string()
}

fn default_ruby_font_size() -> u32 {
    28
}

fn default_ruby_offset_y() -> f32 {
    10.0
}

fn default_ruby_letter_spacing() -> f32 {
    0.0
}

fn default_ruby_unsung_color() -> String {
    "#FFFFFF".to_string()
}

fn default_ruby_sung_color() -> String {
    "#38BDF8".to_string()
}

fn default_ruby_stroke_color() -> String {
    "#0F172A".to_string()
}

fn default_ruby_stroke_width() -> f32 {
    2.0
}

impl Default for RubyStyle {
    fn default() -> Self {
        Self {
            scheme: PhoneticScheme::Pinyin,
            pinyin_tone_mode: default_pinyin_tone_mode(),
            bopomofo_layout: default_bopomofo_layout(),
            jyutping_show_tones: true,
            follow_main_font: false,
            anti_collision: true,
            follow_main_color: Some(true),
            follow_main_stroke: true,
            sung_stroke_enabled: false,
            sung_stroke_color: default_ruby_unsung_color(),
            shadow_depth: default_ruby_shadow_depth(),
            enabled: true,
            animate: true,
            font_family: default_ruby_font_family(),
            font_size: default_ruby_font_size(),
            bold: true,
            offset_y: default_ruby_offset_y(),
            letter_spacing: default_ruby_letter_spacing(),
            follow_lyric_colors: true,
            unsung_color: default_ruby_unsung_color(),
            sung_color: default_ruby_sung_color(),
            stroke_color: default_ruby_stroke_color(),
            stroke_width: default_ruby_stroke_width(),
            shadow: true,
        }
    }
}

#[cfg(test)]
mod phonetic_style_tests {
    use super::*;

    #[test]
    fn legacy_ruby_fields_migrate_without_losing_explicit_settings() {
        let ruby: RubyStyle = serde_json::from_str(r#"{"enabled":true,"font_family":"KaiTi","font_size":24,"letter_spacing":-2.0,"follow_lyric_colors":false}"#).unwrap();
        assert_eq!(ruby.scheme, PhoneticScheme::Pinyin);
        assert_eq!(ruby.font_family, "KaiTi");
        assert_eq!(ruby.font_size, 24);
        assert_eq!(ruby.letter_spacing, -2.0);
        assert!(!ruby.follow_main_color.unwrap_or(ruby.follow_lyric_colors));
        let encoded = serde_json::to_value(&ruby).unwrap();
        assert_eq!(encoded["scheme"], "pinyin");
        assert!(encoded.get("follow_main_color").is_none());
    }

    #[test]
    fn each_scheme_and_sung_border_round_trips() {
        for scheme in ["pinyin", "bopomofo", "jyutping"] {
            let raw = serde_json::json!({"enabled": true, "scheme": scheme, "follow_main_stroke": false, "sung_stroke_enabled": true, "sung_stroke_color": "#FFFFFF"});
            let ruby: RubyStyle = serde_json::from_value(raw).unwrap();
            let encoded = serde_json::to_value(ruby).unwrap();
            assert_eq!(encoded["scheme"], scheme);
            assert_eq!(encoded["sung_stroke_color"], "#FFFFFF");
            assert_eq!(encoded["sung_stroke_enabled"], true);
        }
    }

    #[test]
    fn new_defaults_use_independent_font_and_zero_tracking() {
        let ruby = RubyStyle::default();
        assert!(!ruby.follow_main_font);
        assert!(ruby.anti_collision && ruby.follow_main_stroke);
        assert_eq!(ruby.font_size, 28);
        assert_eq!(ruby.letter_spacing, 0.0);
        assert_ne!(ruby.font_family, "KaiTi");
    }
}

/// Global timing offsets & visibility margins applied across preview and ASS export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricTimingStyle {
    #[serde(default = "default_timing_pre_roll_ms")]
    pub pre_roll_ms: u32,
    #[serde(default = "default_timing_post_roll_ms")]
    pub post_roll_ms: u32,
    #[serde(default = "default_timing_offset_ms")]
    pub offset_ms: i32,
}

fn default_timing_pre_roll_ms() -> u32 {
    2000
}

fn default_timing_post_roll_ms() -> u32 {
    2000
}

fn default_timing_offset_ms() -> i32 {
    -250
}

impl Default for LyricTimingStyle {
    fn default() -> Self {
        Self {
            pre_roll_ms: default_timing_pre_roll_ms(),
            post_roll_ms: default_timing_post_roll_ms(),
            offset_ms: default_timing_offset_ms(),
        }
    }
}

/// Per-layout lyric stage position offsets (pixels in reference canvas coordinates).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutPositionConfig {
    #[serde(default)]
    pub single_offset_x: i32,
    #[serde(default)]
    pub single_offset_y: i32,
    #[serde(default)]
    pub dual_upper_offset_x: i32,
    #[serde(default)]
    pub dual_upper_offset_y: i32,
    #[serde(default)]
    pub dual_lower_offset_x: i32,
    #[serde(default)]
    pub dual_lower_offset_y: i32,
    #[serde(default)]
    pub stack_offset_x: i32,
    #[serde(default)]
    pub stack_offset_y: i32,
    #[serde(default)]
    pub stack_upper_offset_x: i32,
    #[serde(default)]
    pub stack_lower_offset_x: i32,
}

#[cfg(test)]
mod frame_rate_style_tests {
    use super::*;

    #[test]
    fn integer_legacy_and_fractional_fps_deserialize_without_loss() {
        for fps in [serde_json::json!(60), serde_json::json!(120), serde_json::json!(23.976),
                    serde_json::json!(29.97), serde_json::json!(59.94)] {
            let mut value = serde_json::to_value(KaraokeStylePreset::default()).unwrap();
            value["fps"] = fps.clone();
            let style: KaraokeStylePreset = serde_json::from_value(value).unwrap();
            assert_eq!(style.fps, fps.as_f64().unwrap());
            assert_eq!(serde_json::to_value(style).unwrap()["fps"].as_f64(), fps.as_f64());
        }
    }
}

/// Visual styling preset for karaoke effects and export rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaraokeStylePreset {
    pub preset_id: String,
    pub name: String,
    pub layout_mode: LayoutMode,
    pub font_family: String,
    pub font_size: u32,
    pub letter_spacing: f32,
    pub line_spacing: f32,
    pub unsung_color: String,
    pub sung_color: String,
    pub sung_gradient_end: Option<String>,
    pub male_sung_color: String,
    pub female_sung_color: String,
    pub chorus_sung_color: String,
    pub feather_width_px: u32,
    pub leading_glow: bool,
    pub stroke_width: f32,
    pub stroke_color: String,
    pub shadow_depth: f32,
    pub shadow_color: String,
    pub glow_radius: f32,
    pub fade_in_ms: u32,
    pub fade_out_ms: u32,
    pub safe_margin_h: u32,
    pub safe_margin_v: u32,
    pub show_ruby: bool,
    pub show_translation: bool,
    pub show_countdown_dots: bool,
    pub countdown_gap_threshold_ms: u64,
    pub video_width: u32,
    pub video_height: u32,
    pub fps: f64,
    #[serde(default = "default_wipe_style")]
    pub wipe_style: String,
    #[serde(default)]
    pub inner_stroke_width: f32,
    #[serde(default = "default_inner_stroke_color")]
    pub inner_stroke_color: String,
    #[serde(default)]
    pub sung_stroke_color: String,
    #[serde(default = "default_active_glyph_scale")]
    pub active_glyph_scale: f32,
    #[serde(default = "default_active_glyph_lift_px")]
    pub active_glyph_lift_px: f32,
    #[serde(default = "default_true")]
    pub particle_sparkles: bool,
    #[serde(default)]
    pub safe_title_guide: bool,
    #[serde(default)]
    pub transition: LyricTransitionStyle,
    #[serde(default)]
    pub indicator: IntroIndicatorStyle,
    #[serde(default)]
    pub ruby: RubyStyle,
    #[serde(default)]
    pub timing: LyricTimingStyle,
    #[serde(default)]
    pub position: LayoutPositionConfig,
}

fn default_wipe_style() -> String {
    "feathered_wipe".to_string()
}

fn default_inner_stroke_color() -> String {
    "#FFFFFF".to_string()
}

fn default_active_glyph_scale() -> f32 {
    1.08
}

fn default_active_glyph_lift_px() -> f32 {
    4.0
}

impl Default for KaraokeStylePreset {
    fn default() -> Self {
        Self {
            preset_id: "classic_ktv_dual_blue_gold".to_string(),
            name: "经典 KTV 双行蓝白/粉白对唱".to_string(),
            layout_mode: LayoutMode::DualAlternating,
            font_family: "PingFang SC".to_string(),
            font_size: 64,
            letter_spacing: 2.0,
            line_spacing: 18.0,
            unsung_color: "#FFFFFF".to_string(),
            sung_color: "#38BDF8".to_string(),
            sung_gradient_end: Some("#2563EB".to_string()),
            male_sung_color: "#38BDF8".to_string(),
            female_sung_color: "#F472B6".to_string(),
            chorus_sung_color: "#FACC15".to_string(),
            feather_width_px: 18,
            leading_glow: true,
            stroke_width: 3.5,
            stroke_color: "#0F172A".to_string(),
            shadow_depth: 3.0,
            shadow_color: "#000000AA".to_string(),
            glow_radius: 8.0,
            fade_in_ms: 350,
            fade_out_ms: 350,
            safe_margin_h: 96,
            safe_margin_v: 72,
            show_ruby: true,
            show_translation: true,
            show_countdown_dots: true,
            countdown_gap_threshold_ms: 4000,
            video_width: 1920,
            video_height: 1080,
            fps: 60.0,
            wipe_style: default_wipe_style(),
            inner_stroke_width: 0.0,
            inner_stroke_color: default_inner_stroke_color(),
            sung_stroke_color: String::new(),
            active_glyph_scale: default_active_glyph_scale(),
            active_glyph_lift_px: default_active_glyph_lift_px(),
            particle_sparkles: true,
            safe_title_guide: false,
            transition: LyricTransitionStyle::default(),
            indicator: IntroIndicatorStyle::default(),
            ruby: RubyStyle::default(),
            timing: LyricTimingStyle::default(),
            position: LayoutPositionConfig::default(),
        }
    }
}

/// Complete song karaoke project document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioTrack {
    pub track_id: String,
    pub name: String,
    pub role: String,
    pub file_path: String,
    pub wav_path: Option<String>,
    pub offset_ms: i64,
    #[serde(default)]
    pub offset_samples_44100: Option<i64>,
    pub duration_ms: u64,
    pub enabled: bool,
    pub solo: bool,
    pub volume: f32,
    pub invert_phase: bool,
    pub locked: bool,
    pub color: Option<String>,
    pub align_confidence: Option<f32>,
    pub align_drift_ppm: Option<f32>,
}

impl Default for AudioTrack {
    fn default() -> Self {
        Self {
            track_id: "A1".to_string(),
            name: "Master".to_string(),
            role: "master".to_string(),
            file_path: String::new(),
            wav_path: None,
            offset_ms: 0,
            offset_samples_44100: None,
            duration_ms: 0,
            enabled: true,
            solo: false,
            volume: 1.0,
            invert_phase: false,
            locked: false,
            color: None,
            align_confidence: None,
            align_drift_ppm: None,
        }
    }
}

/// Maximum number of simultaneous subtitle tracks supported in a project.
pub const MAX_SUBTITLE_TRACKS: usize = 5;

/// One subtitle track inside a multi-subtitle karaoke project (S1..S5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubtitleTrack {
    pub track_id: String,
    pub name: String,
    pub kind: String,
    pub lang: Option<String>,
    pub source_path: Option<String>,
    pub raw_lyrics: String,
    pub visible: bool,
    pub locked: bool,
    pub color: Option<String>,
    pub lines: Vec<LyricLine>,
    #[serde(default)]
    pub style_override: Option<serde_json::Value>,
    #[serde(default)]
    pub line_style_overrides: BTreeMap<String, serde_json::Value>,
}

impl Default for SubtitleTrack {
    fn default() -> Self {
        Self {
            track_id: "S1".to_string(),
            name: "Track 1".to_string(),
            kind: "standard".to_string(),
            lang: None,
            source_path: None,
            raw_lyrics: String::new(),
            visible: true,
            locked: false,
            color: None,
            lines: Vec::new(),
            style_override: None,
            line_style_overrides: BTreeMap::new(),
        }
    }
}

/// Complete song karaoke project document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongProject {
    pub project_version: String,
    pub title: String,
    pub artist: String,
    pub audio_path: String,
    /// Original audio/video input, distinct from the decoded playback WAV.
    #[serde(default)]
    pub source_media_path: Option<String>,
    pub vocal_stem_path: Option<String>,
    pub background_media_path: Option<String>,
    pub instrumental_audio_path: Option<String>,
    pub sample_rate: u32,
    pub duration_ms: u64,
    pub bpm: f32,
    pub style_preset: KaraokeStylePreset,
    /// Preserve partial overrides and future renderer keys without lossy conversion.
    #[serde(default)]
    pub line_style_overrides: BTreeMap<String, serde_json::Value>,
    /// Multi-track timeline audio tracks (Master, Minus-One, Vocal, Guide, Custom).
    #[serde(default)]
    pub audio_tracks: Vec<AudioTrack>,
    /// Multi-track subtitle layers (up to MAX_SUBTITLE_TRACKS = 5: S1..S5).
    #[serde(default)]
    pub subtitle_tracks: Vec<SubtitleTrack>,
    /// Currently active subtitle track mirrored in `lines` and `line_style_overrides`.
    #[serde(default)]
    pub active_subtitle_track_id: Option<String>,
    pub lines: Vec<LyricLine>,
}

impl SongProject {
    /// Synchronizes `lines` and `line_style_overrides` back into the active track of
    /// `subtitle_tracks` (enforcing `MAX_SUBTITLE_TRACKS`), so single-track operations
    /// and multi-track persistence stay consistent.
    pub fn sync_active_subtitle_track(&mut self) {
        if self.subtitle_tracks.len() > MAX_SUBTITLE_TRACKS {
            self.subtitle_tracks.truncate(MAX_SUBTITLE_TRACKS);
        }
        if self.subtitle_tracks.is_empty() {
            return;
        }
        let active_id = self
            .active_subtitle_track_id
            .clone()
            .filter(|id| self.subtitle_tracks.iter().any(|t| &t.track_id == id))
            .unwrap_or_else(|| self.subtitle_tracks[0].track_id.clone());
        self.active_subtitle_track_id = Some(active_id.clone());
        if let Some(trk) = self
            .subtitle_tracks
            .iter_mut()
            .find(|t| t.track_id == active_id)
        {
            trk.lines = self.lines.clone();
            trk.line_style_overrides = self.line_style_overrides.clone();
        }
    }
}

impl Default for SongProject {
    fn default() -> Self {
        Self {
            project_version: "1.0.0".to_string(),
            title: "Untitled Song".to_string(),
            artist: "Unknown Artist".to_string(),
            audio_path: String::new(),
            source_media_path: None,
            vocal_stem_path: None,
            background_media_path: None,
            instrumental_audio_path: None,
            sample_rate: 44100,
            duration_ms: 0,
            bpm: 90.0,
            style_preset: KaraokeStylePreset::default(),
            line_style_overrides: BTreeMap::new(),
            audio_tracks: Vec::new(),
            subtitle_tracks: Vec::new(),
            active_subtitle_track_id: None,
            lines: Vec::new(),
        }
    }
}
