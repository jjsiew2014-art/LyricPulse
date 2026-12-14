use karaoke_core::{
    IntroIndicatorStyle, KaraokeStylePreset, LayoutMode, LyricLine, LyricToken, SingerRole,
    SongProject, TransitionPhaseStyle,
};

/// Converts `#RRGGBB` or `#RRGGBBAA` to ASS `&HAABBGGRR` color string.
/// Note: In ASS, `00` alpha is fully opaque and `FF` alpha is fully transparent.
pub fn hex_to_ass_color(hex: &str) -> String {
    let cleaned = hex.trim().trim_start_matches('#');
    let bytes = match cleaned.len() {
        6 => {
            let r = u8::from_str_radix(&cleaned[0..2], 16).unwrap_or(255);
            let g = u8::from_str_radix(&cleaned[2..4], 16).unwrap_or(255);
            let b = u8::from_str_radix(&cleaned[4..6], 16).unwrap_or(255);
            (0u8, b, g, r)
        }
        8 => {
            let r = u8::from_str_radix(&cleaned[0..2], 16).unwrap_or(255);
            let g = u8::from_str_radix(&cleaned[2..4], 16).unwrap_or(255);
            let b = u8::from_str_radix(&cleaned[4..6], 16).unwrap_or(255);
            let a = u8::from_str_radix(&cleaned[6..8], 16).unwrap_or(255);
            (255u8.saturating_sub(a), b, g, r)
        }
        _ => (0, 255, 255, 255),
    };
    format!("&H{:02X}{:02X}{:02X}{:02X}", bytes.0, bytes.1, bytes.2, bytes.3)
}

/// Formats milliseconds into ASS timestamp `H:MM:SS.cs`.
pub fn format_ass_time(ms: u64) -> String {
    let total_cs = (ms + 5) / 10;
    let cs = total_cs % 100;
    let total_sec = total_cs / 100;
    let sec = total_sec % 60;
    let total_min = total_sec / 60;
    let min = total_min % 60;
    let hour = total_min / 60;
    format!("{hour}:{min:02}:{sec:02}.{cs:02}")
}

fn style_name_for_role(role: SingerRole) -> &'static str {
    match role {
        SingerRole::Default => "KTV_Default",
        SingerRole::Male => "KTV_Male",
        SingerRole::Female => "KTV_Female",
        SingerRole::Chorus => "KTV_Chorus",
    }
}

fn wipe_tag_for_style(wipe_style: &str) -> &'static str {
    match wipe_style {
        "hard_clip" => "\\k",
        "outline_sweep" => "\\ko",
        _ => "\\kf",
    }
}

fn format_token_kf(token: &LyricToken, wipe_style: &str) -> String {
    let total_cs = ((token.duration_ms() + 5) / 10).max(1);
    let tag = wipe_tag_for_style(wipe_style);
    if token.sub_curves.is_empty() {
        return format!("{{{tag}{total_cs}}}{}", escape_ass_text(&token.text));
    }

    // Distribute total centiseconds across sub_curves so melisma wipe speeds vary smoothly.
    let weight_sum: f32 = token
        .sub_curves
        .iter()
        .map(|s| s.duration_ms.max(1) as f32)
        .sum();
    let mut tags = String::new();
    let mut remaining = total_cs;
    let last_idx = token.sub_curves.len() - 1;

    for (idx, seg) in token.sub_curves.iter().enumerate() {
        let seg_cs = if idx == last_idx {
            remaining.max(1)
        } else {
            let prop = (seg.duration_ms.max(1) as f32 / weight_sum) * (total_cs as f32);
            let val = (prop.round() as u64).clamp(1, remaining.saturating_sub(1).max(1));
            remaining = remaining.saturating_sub(val);
            val
        };
        tags.push_str(&format!("{{{tag}{seg_cs}}}"));
    }
    tags.push_str(&escape_ass_text(&token.text));
    tags
}

fn escape_ass_text(text: &str) -> String {
    text.replace('{', "\\{").replace('}', "\\}")
}

fn shift_ms(ms: u64, offset_ms: i64) -> u64 {
    (ms as i64 + offset_ms).max(0) as u64
}

fn build_line_karaoke_body(
    line: &LyricLine,
    display_start_ms: u64,
    offset_ms: i64,
    ruby_mode: bool,
    wipe_style: &str,
) -> String {
    let mut body = String::new();
    if line.tokens.is_empty() {
        return body;
    }

    let first_start = shift_ms(line.tokens[0].start_ms, offset_ms);
    if first_start > display_start_ms {
        let lead_cs = (first_start - display_start_ms) / 10;
        if lead_cs > 0 {
            body.push_str(&format!("{{\\k{lead_cs}}}"));
        }
    }

    let mut cursor_ms = first_start;
    for tok in &line.tokens {
        let tok_start = shift_ms(tok.start_ms, offset_ms);
        let tok_end = shift_ms(tok.end_ms, offset_ms).max(tok_start);
        if tok_start > cursor_ms + 15 {
            let gap_cs = (tok_start - cursor_ms) / 10;
            if gap_cs > 0 {
                body.push_str(&format!("{{\\k{gap_cs}}}"));
            }
        }
        if ruby_mode {
            let total_cs = ((tok_end.saturating_sub(tok_start) + 5) / 10).max(1);
            let r_text = tok.ruby.as_deref().unwrap_or(" ");
            body.push_str(&format!("{{\\kf{total_cs}}}{} ", escape_ass_text(r_text)));
        } else {
            body.push_str(&format_token_kf(tok, wipe_style));
        }
        cursor_ms = tok_end;
    }
    body
}

fn transition_applies(scope: &str, idx: usize, is_paragraph_start: bool) -> bool {
    match scope {
        "first_line_only" => idx == 0,
        "paragraph_starts" => is_paragraph_start,
        "non_first_lines" => idx > 0,
        _ => true,
    }
}

fn resolve_out_phase(in_eff: &TransitionPhaseStyle, out_eff: &TransitionPhaseStyle) -> TransitionPhaseStyle {
    if out_eff.effect_type == "same_as_in" {
        TransitionPhaseStyle {
            enabled: out_eff.enabled,
            duration_ms: out_eff.duration_ms,
            effect_type: in_eff.effect_type.clone(),
            blur_strength: in_eff.blur_strength,
            blur_direction: in_eff.blur_direction.clone(),
            letter_spacing_delta: in_eff.letter_spacing_delta,
            distance_px: in_eff.distance_px,
            scale_pct: in_eff.scale_pct,
            easing: in_eff.easing.clone(),
        }
    } else {
        out_eff.clone()
    }
}

fn build_ass_transition_tags(
    st: &KaraokeStylePreset,
    idx: usize,
    is_paragraph_start: bool,
    display_ms: u64,
    pos_x: u32,
    pos_y: u32,
    align: u8,
) -> String {
    let tr_cfg = &st.transition;
    if !tr_cfg.enabled || !transition_applies(&tr_cfg.display_scope, idx, is_paragraph_start) {
        return format!("\\an{align}\\pos({pos_x},{pos_y})");
    }

    let in_eff = &tr_cfg.in_effect;
    let out_eff = resolve_out_phase(in_eff, &tr_cfg.out_effect);

    let in_ms = if in_eff.enabled && in_eff.effect_type != "none" {
        in_eff.duration_ms.min(display_ms as u32)
    } else {
        0
    };
    let out_ms = if out_eff.enabled && out_eff.effect_type != "none" {
        out_eff.duration_ms.min(display_ms as u32)
    } else {
        0
    };
    let out_start = display_ms.saturating_sub(out_ms as u64);

    let mut pos_tag = format!("\\an{align}\\pos({pos_x},{pos_y})");
    if in_ms > 0 {
        let d = in_eff.distance_px.round() as i32;
        let (sx, sy) = match in_eff.effect_type.as_str() {
            "slide_up" => (pos_x as i32, (pos_y as i32) + d),
            "slide_down" => (pos_x as i32, (pos_y as i32) - d),
            "slide_left" => ((pos_x as i32) - d, pos_y as i32),
            "slide_right" => ((pos_x as i32) + d, pos_y as i32),
            _ => (pos_x as i32, pos_y as i32),
        };
        if sx != pos_x as i32 || sy != pos_y as i32 {
            pos_tag = format!("\\an{align}\\move({sx},{sy},{pos_x},{pos_y},0,{in_ms})");
        }
    }

    let mut fx = String::new();
    if in_ms > 0 || out_ms > 0 {
        fx.push_str(&format!("\\fad({in_ms},{out_ms})"));
    }

    if in_ms > 0 {
        let sc = in_eff.scale_pct.round().clamp(10.0, 300.0) as i32;
        if in_eff.effect_type == "zoom_in" {
            fx.push_str(&format!("\\fscx{sc}\\fscy{sc}\\t(0,{in_ms},\\fscx100\\fscy100)"));
        } else if in_eff.effect_type == "zoom_out" {
            let large = (200 - sc).max(115);
            fx.push_str(&format!("\\fscx{large}\\fscy{large}\\t(0,{in_ms},\\fscx100\\fscy100)"));
        }
        let blur_in = if in_eff.effect_type == "blur_focus" {
            in_eff.blur_strength.max(6.0)
        } else {
            in_eff.blur_strength
        };
        if blur_in > 0.05 {
            fx.push_str(&format!("\\blur{blur_in:.1}\\t(0,{in_ms},\\blur0)"));
        }
        if in_eff.letter_spacing_delta.abs() > 0.05 {
            let sp_start = st.letter_spacing + in_eff.letter_spacing_delta;
            fx.push_str(&format!(
                "\\fsp{sp_start:.1}\\t(0,{in_ms},\\fsp{:.1})",
                st.letter_spacing
            ));
        }
    }

    if out_ms > 0 {
        let sc_out = out_eff.scale_pct.round().clamp(10.0, 300.0) as i32;
        if out_eff.effect_type == "zoom_in" {
            fx.push_str(&format!(
                "\\t({out_start},{display_ms},\\fscx{sc_out}\\fscy{sc_out})"
            ));
        } else if out_eff.effect_type == "zoom_out" {
            let large = (200 - sc_out).max(115);
            fx.push_str(&format!(
                "\\t({out_start},{display_ms},\\fscx{large}\\fscy{large})"
            ));
        }
        let blur_out = if out_eff.effect_type == "blur_focus" {
            out_eff.blur_strength.max(6.0)
        } else {
            out_eff.blur_strength
        };
        if blur_out > 0.05 {
            fx.push_str(&format!("\\t({out_start},{display_ms},\\blur{blur_out:.1})"));
        }
        if out_eff.letter_spacing_delta.abs() > 0.05 {
            let sp_end = st.letter_spacing + out_eff.letter_spacing_delta;
            fx.push_str(&format!("\\t({out_start},{display_ms},\\fsp{sp_end:.1})"));
        }
    }

    format!("{pos_tag}{fx}")
}

fn format_indicator_ass_text(
    ind: &IntroIndicatorStyle,
    step_idx: usize,
    fill_ass: &str,
    ov_fill_ass: &str,
) -> String {
    let count = ind.count.clamp(1, 12) as usize;
    let glyph = match ind.indicator_type.as_str() {
        "volume_bars" => "▮",
        "stars" => "★",
        "notes" => "♪",
        _ => "●",
    };

    if ind.indicator_type == "numeric" {
        let num = count.saturating_sub(step_idx).max(1);
        return format!("{num}");
    }

    if ind.indicator_type == "progress_bar" {
        let rem = count.saturating_sub(step_idx).max(1);
        return vec!["▬"; rem].join("");
    }

    if ind.countdown_mode == "overlay_sweep" {
        let mut parts = Vec::with_capacity(count);
        for i in 0..count {
            let step_slot = if ind.direction == "rtl" { count - 1 - i } else { i };
            let col = if step_slot <= step_idx { ov_fill_ass } else { fill_ass };
            parts.push(format!("{{\\1c{col}}}{glyph}"));
        }
        return parts.join(" ");
    }

    let rem = count.saturating_sub(step_idx).max(1);
    vec![glyph; rem].join(" ")
}

fn estimate_line_width_px(line: &LyricLine, st: &KaraokeStylePreset) -> i32 {
    let font_px = st.font_size.max(12) as f32;
    let letter_sp = st.letter_spacing.max(0.0);
    let mut w = 0.0_f32;
    let mut char_count = 0usize;
    for tok in &line.tokens {
        for ch in tok.text.chars() {
            char_count += 1;
            let cw = if ch.is_ascii_whitespace() {
                font_px * 0.30
            } else if ch.is_ascii() {
                font_px * 0.56
            } else {
                font_px * 1.0
            };
            w += cw;
        }
    }
    if char_count > 1 {
        w += (char_count - 1) as f32 * letter_sp;
    }
    let max_w = st.video_width.saturating_sub(st.safe_margin_h * 2).max(font_px as u32) as f32;
    w.round().clamp(font_px, max_w) as i32
}

fn compute_slot_geometry(
    idx: usize,
    style: &KaraokeStylePreset,
) -> (u8, u32, u32) {
    let w = style.video_width;
    let h = style.video_height;
    let trans_pad = if style.show_translation {
        (style.font_size as f32 * 0.72) as u32
    } else {
        0
    };
    let ruby_pad = if style.show_ruby && style.ruby.enabled {
        style.ruby.font_size.clamp(12, 72) + (style.ruby.offset_y.max(0.0).round() as u32)
    } else {
        0
    };

    let clamp_coord = |base: i32, delta: i32, max_v: u32| -> u32 {
        (base + delta).clamp(0, max_v as i32) as u32
    };
    let p = &style.position;

    let y_lower = h.saturating_sub(style.safe_margin_v + trans_pad);
    let row_gap = style.font_size + (style.line_spacing.max(8.0) as u32) + ruby_pad + trans_pad;
    let y_upper = y_lower.saturating_sub(row_gap);

    match style.layout_mode {
        LayoutMode::SingleLine => (
            2,
            clamp_coord((w / 2) as i32, p.single_offset_x, w),
            clamp_coord(y_lower as i32, p.single_offset_y, h),
        ),
        LayoutMode::VerticalStack => {
            if idx % 2 == 0 {
                (
                    2,
                    clamp_coord((w / 2) as i32, p.stack_offset_x + p.stack_upper_offset_x, w),
                    clamp_coord(y_upper as i32, p.stack_offset_y, h),
                )
            } else {
                (
                    2,
                    clamp_coord((w / 2) as i32, p.stack_offset_x + p.stack_lower_offset_x, w),
                    clamp_coord(y_lower as i32, p.stack_offset_y, h),
                )
            }
        }
        LayoutMode::DualAlternating => {
            if idx % 2 == 0 {
                (
                    1,
                    clamp_coord(style.safe_margin_h as i32, p.dual_upper_offset_x, w),
                    clamp_coord(y_upper as i32, p.dual_upper_offset_y, h),
                )
            } else {
                (
                    3,
                    clamp_coord(w.saturating_sub(style.safe_margin_h) as i32, p.dual_lower_offset_x, w),
                    clamp_coord(y_lower as i32, p.dual_lower_offset_y, h),
                )
            }
        }
    }
}

/// Compiles a complete `SongProject` into a broadcast-grade `.ass` subtitle script.
pub fn compile_ass(project: &SongProject) -> String {
    let st = &project.style_preset;
    let mut out = String::new();

    out.push_str("[Script Info]\n");
    out.push_str("; Generated by LyricPulse\n");
    out.push_str(&format!("Title: {} - {}\n", project.title, project.artist));
    out.push_str("ScriptType: v4.00+\n");
    out.push_str(&format!("PlayResX: {}\n", st.video_width));
    out.push_str(&format!("PlayResY: {}\n", st.video_height));
    out.push_str("WrapStyle: 2\n");
    out.push_str("ScaledBorderAndShadow: yes\n\n");

    let unsung = hex_to_ass_color(&st.unsung_color);
    let sung_default = hex_to_ass_color(&st.sung_color);
    let sung_male = hex_to_ass_color(&st.male_sung_color);
    let sung_female = hex_to_ass_color(&st.female_sung_color);
    let sung_chorus = hex_to_ass_color(&st.chorus_sung_color);
    let outline = hex_to_ass_color(&st.stroke_color);
    let inner_outline = hex_to_ass_color(&st.inner_stroke_color);
    let shadow = hex_to_ass_color(&st.shadow_color);

    let ruby_font = if st.ruby.follow_main_font {
        st.font_family.as_str()
    } else if st.ruby.font_family.trim().is_empty() {
        if cfg!(target_os = "windows") { "Microsoft YaHei" }
        else if cfg!(target_os = "macos") { "PingFang SC" }
        else { "Noto Sans CJK SC" }
    } else {
        st.ruby.font_family.trim()
    };
    let ruby_size = st.ruby.font_size.clamp(12, 72);
    let ruby_bold: i32 = if st.ruby.bold { -1 } else { 0 };
    let ruby_sung = if st.ruby.follow_main_color.unwrap_or(st.ruby.follow_lyric_colors) {
        sung_default.clone()
    } else {
        hex_to_ass_color(&st.ruby.sung_color)
    };
    let ruby_unsung = if st.ruby.follow_main_color.unwrap_or(st.ruby.follow_lyric_colors) {
        unsung.clone()
    } else {
        hex_to_ass_color(&st.ruby.unsung_color)
    };
    let ruby_outline = if st.ruby.follow_main_stroke {
        outline.clone()
    } else {
        hex_to_ass_color(&st.ruby.stroke_color)
    };
    let ruby_shadow = if st.ruby.shadow {
        st.ruby.shadow_depth.max(0.0)
    } else {
        0.0
    };
    let trans_size = ((st.font_size as f32) * 0.54).round().max(20.0) as u32;
    let cue_size = (st.indicator.size.round().clamp(16.0, 96.0)) as u32;

    out.push_str("[V4+ Styles]\n");
    out.push_str("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n");

    let emit_style = |name: &str, size: u32, primary: &str, secondary: &str, border_col: &str, spacing: f32, outline_w: f32| -> String {
        format!(
            "Style: {name},{},{size},{primary},{secondary},{border_col},{shadow},-1,0,0,0,100,100,{:.1},0,1,{:.1},{:.1},2,{},{},{},1\n",
            st.font_family, spacing, outline_w, st.shadow_depth, st.safe_margin_h, st.safe_margin_h, st.safe_margin_v
        )
    };

    let outer_w = st.stroke_width + st.inner_stroke_width.max(0.0);
    // Note ASS karaoke semantics: SecondaryColour = unsung, PrimaryColour = sung
    out.push_str(&emit_style("KTV_Default", st.font_size, &sung_default, &unsung, &outline, st.letter_spacing, outer_w));
    out.push_str(&emit_style("KTV_Male", st.font_size, &sung_male, &unsung, &outline, st.letter_spacing, outer_w));
    out.push_str(&emit_style("KTV_Female", st.font_size, &sung_female, &unsung, &outline, st.letter_spacing, outer_w));
    out.push_str(&emit_style("KTV_Chorus", st.font_size, &sung_chorus, &unsung, &outline, st.letter_spacing, outer_w));
    if st.glow_radius > 0.0 {
        out.push_str(&emit_style("KTV_Glow", st.font_size, &sung_default, &unsung, &sung_default, st.letter_spacing, outer_w + st.glow_radius * 0.5));
    }
    if st.inner_stroke_width > 0.0 {
        out.push_str(&emit_style("KTV_InnerStroke", st.font_size, &sung_default, &unsung, &inner_outline, st.letter_spacing, st.inner_stroke_width));
    }
    out.push_str(&format!(
        "Style: KTV_Ruby,{ruby_font},{ruby_size},{ruby_sung},{ruby_unsung},{ruby_outline},{shadow},{ruby_bold},0,0,0,100,100,{:.1},0,1,{:.1},{:.1},2,{},{},{},1\n",
        st.ruby.letter_spacing,
        st.ruby.stroke_width.max(0.0),
        ruby_shadow,
        st.safe_margin_h,
        st.safe_margin_h,
        st.safe_margin_v
    ));
    out.push_str(&emit_style("KTV_Translation", trans_size, &unsung, &unsung, &outline, 0.5, (st.stroke_width * 0.7).max(1.5)));

    let ind_fill = hex_to_ass_color(&st.indicator.fill_color);
    let ind_stroke = hex_to_ass_color(&st.indicator.stroke_color);
    let ind_shadow = if st.indicator.shadow { st.shadow_depth.max(1.5) } else { 0.0 };
    out.push_str(&format!(
        "Style: KTV_Countdown,{},{cue_size},{ind_fill},{ind_fill},{ind_stroke},{shadow},-1,0,0,0,100,100,4.0,0,1,{:.1},{:.1},2,{},{},{},1\n",
        st.font_family, st.indicator.stroke_width, ind_shadow, st.safe_margin_h, st.safe_margin_h, st.safe_margin_v
    ));

    out.push_str("\n[Events]\n");
    out.push_str("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");

    let num_slots = match st.layout_mode {
        LayoutMode::SingleLine => 1usize,
        LayoutMode::DualAlternating | LayoutMode::VerticalStack => 2usize,
    };
    let mut slot_last_end: Vec<u64> = vec![0; num_slots];
    let timing_pre_roll = st.timing.pre_roll_ms as u64;
    let timing_post_roll = st.timing.post_roll_ms as u64;
    let timing_offset = st.timing.offset_ms as i64;

    for (idx, line) in project.lines.iter().enumerate() {
        let slot = idx % num_slots;
        let line_start = shift_ms(line.start_ms, timing_offset);
        let line_end = shift_ms(line.end_ms, timing_offset).max(line_start);
        let next_same_slot_start = project
            .lines
            .iter()
            .skip(idx + num_slots)
            .step_by(num_slots)
            .next()
            .map(|l| shift_ms(l.start_ms, timing_offset));

        let raw_start = line_start.saturating_sub(timing_pre_roll);
        let display_start = raw_start.max(slot_last_end[slot]);
        let raw_end = line_end.saturating_add(timing_post_roll);
        let display_end = match next_same_slot_start {
            Some(ns) => raw_end.min(ns.saturating_sub(120)).max(line_end),
            None => raw_end,
        };
        slot_last_end[slot] = display_end;

        let (align, pos_x, pos_y) = compute_slot_geometry(idx, st);
        let prev_end = if idx == 0 {
            0
        } else {
            shift_ms(project.lines[idx - 1].end_ms, timing_offset)
        };
        let gap_before = line_start.saturating_sub(prev_end);
        let is_paragraph_start = idx == 0 || gap_before >= st.indicator.paragraph_gap_threshold_ms;
        let display_ms = display_end.saturating_sub(display_start);
        let geom_and_fx = build_ass_transition_tags(
            st,
            idx,
            is_paragraph_start,
            display_ms,
            pos_x,
            pos_y,
            align,
        );

        // 1. Intro Countdown Indicator before first line or new paragraphs
        let ind = &st.indicator;
        let ind_eligible = ind.enabled
            && st.show_countdown_dots
            && line.countdown_dots
            && ((idx == 0 && line_start >= 500)
                || (ind.show_on_new_paragraph && gap_before >= ind.paragraph_gap_threshold_ms));
        if ind_eligible {
            let count = ind.count.clamp(1, 12) as u64;
            let beat_ms = ((60_000.0 / project.bpm.max(40.0)).round() as u64).clamp(350, 750);
            let step_ms = if ind.beat_sync {
                beat_ms
            } else {
                (ind.duration_ms as u64 / count.max(1)).max(120)
            };
            let dot_y = (pos_y as i32
                - st.font_size as i32
                - ruby_size as i32
                - ind.gap_to_lyrics.round() as i32
                + ind.offset_y.round() as i32)
                .max(12);
            let est_line_w = estimate_line_width_px(line, st);
            let px_i32 = pos_x as i32;
            let (line_left_x, line_center_x, line_right_x) = match align {
                1 => (px_i32, px_i32 + est_line_w / 2, px_i32 + est_line_w),
                3 => (px_i32 - est_line_w, px_i32 - est_line_w / 2, px_i32),
                _ => (px_i32 - est_line_w / 2, px_i32, px_i32 + est_line_w / 2),
            };
            let (ind_align, base_ind_x) = match ind.align.as_str() {
                "center" => (2u8, line_center_x),
                "right" => (3u8, line_right_x),
                _ => (1u8, line_left_x),
            };
            let ind_x = (base_ind_x + ind.offset_x.round() as i32).clamp(0, st.video_width as i32);
            let ov_fill = hex_to_ass_color(&ind.overlay_fill_color);
            for step_idx in 0..(count as usize) {
                let rem_steps = count - step_idx as u64;
                let c_start = line_start.saturating_sub(rem_steps * step_ms);
                let c_end = line_start.saturating_sub((rem_steps - 1) * step_ms);
                if c_end > c_start {
                    let cue_txt = format_indicator_ass_text(ind, step_idx, &ind_fill, &ov_fill);
                    out.push_str(&format!(
                        "Dialogue: 2,{},{},KTV_Countdown,,0,0,0,,{{\\an{ind_align}\\pos({ind_x},{dot_y})}}{cue_txt}\n",
                        format_ass_time(c_start),
                        format_ass_time(c_end)
                    ));
                }
            }
        }

        // 2. Main Karaoke Line & Multi-layer Glow / Dual-Stroke Layers
        let style_name = style_name_for_role(line.role);
        let t_start = format_ass_time(display_start);
        let t_end = format_ass_time(display_end);
        let body = build_line_karaoke_body(line, display_start, timing_offset, false, &st.wipe_style);

        if st.glow_radius > 0.0 {
            let role_col = match line.role {
                SingerRole::Default => &sung_default,
                SingerRole::Male => &sung_male,
                SingerRole::Female => &sung_female,
                SingerRole::Chorus => &sung_chorus,
            };
            out.push_str(&format!(
                "Dialogue: 0,{t_start},{t_end},KTV_Glow,,0,0,0,,{{{geom_and_fx}\\blur{:.1}\\1c{role_col}\\3c{role_col}\\1a&HA8&\\3a&HA8&}}{body}\n",
                st.glow_radius * 0.55
            ));
        }

        out.push_str(&format!(
            "Dialogue: 1,{t_start},{t_end},{style_name},,0,0,0,,{{{geom_and_fx}}}{body}\n",
        ));

        if st.inner_stroke_width > 0.0 {
            let role_col = match line.role {
                SingerRole::Default => &sung_default,
                SingerRole::Male => &sung_male,
                SingerRole::Female => &sung_female,
                SingerRole::Chorus => &sung_chorus,
            };
            out.push_str(&format!(
                "Dialogue: 2,{t_start},{t_end},KTV_InnerStroke,,0,0,0,,{{{geom_and_fx}\\1c{role_col}}}{body}\n",
            ));
        }

        // 3. Ruby Phonetics Sub-track (Jyutping / Pinyin)
        if st.show_ruby && st.ruby.enabled && line.tokens.iter().any(|t| t.ruby.is_some()) {
            let ruby_y = pos_y.saturating_sub(st.font_size + st.ruby.offset_y.max(0.0).round() as u32);
            let (ruby_fx, ruby_body) = if st.ruby.animate {
                (
                    build_ass_transition_tags(
                        st,
                        idx,
                        is_paragraph_start,
                        display_ms,
                        pos_x,
                        ruby_y,
                        align,
                    ),
                    build_line_karaoke_body(line, display_start, timing_offset, true, &st.wipe_style),
                )
            } else {
                let static_body = line
                    .tokens
                    .iter()
                    .map(|t| format!("{} ", escape_ass_text(t.ruby.as_deref().unwrap_or(" "))))
                    .collect::<String>();
                (format!("\\an{align}\\pos({pos_x},{ruby_y})"), static_body)
            };
            out.push_str(&format!(
                "Dialogue: 2,{t_start},{t_end},KTV_Ruby,,0,0,0,,{{{ruby_fx}}}{ruby_body}\n",
            ));
        }

        // 4. Bilingual Translation Sub-track
        if st.show_translation {
            if let Some(ref trans) = line.translation_text {
                if !trans.trim().is_empty() {
                    let trans_y = pos_y.saturating_add(trans_size + 8);
                    let trans_fx = build_ass_transition_tags(
                        st,
                        idx,
                        is_paragraph_start,
                        display_ms,
                        pos_x,
                        trans_y,
                        align,
                    );
                    out.push_str(&format!(
                        "Dialogue: 0,{t_start},{t_end},KTV_Translation,,0,0,0,,{{{trans_fx}}}{}\n",
                        escape_ass_text(trans.trim()),
                    ));
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use karaoke_core::{SubCurveSegment, TokenStatus};

    #[test]
    fn test_hex_to_ass_color_and_time() {
        assert_eq!(hex_to_ass_color("#38BDF8"), "&H00F8BD38");
        assert_eq!(hex_to_ass_color("#000000AA"), "&H55000000");
        assert_eq!(format_ass_time(65230), "0:01:05.23");
    }

    #[test]
    fn test_compile_ass_includes_duet_ruby_translation_and_countdown() {
        let mut proj = SongProject::default();
        proj.title = "Test".to_string();
        proj.lines.push(LyricLine {
            line_id: "L001".to_string(),
            role: SingerRole::Male,
            layout_slot: "upper_left".to_string(),
            start_ms: 4800,
            end_ms: 5600,
            pre_roll_ms: 1000,
            post_roll_ms: 400,
            countdown_dots: true,
            translation_text: Some("Today".to_string()),
            tokens: vec![LyricToken {
                token_id: "T001".to_string(),
                text: "今".to_string(),
                ruby: Some("gam1".to_string()),
                lang: "yue".to_string(),
                start_ms: 4800,
                end_ms: 5600,
                confidence: 0.95,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: vec![
                    SubCurveSegment {
                        offset_ms: 0,
                        duration_ms: 300,
                        weight: 0.4,
                    },
                    SubCurveSegment {
                        offset_ms: 300,
                        duration_ms: 500,
                        weight: 0.6,
                    },
                ],
            }],
        });

        let ass = compile_ass(&proj);
        assert!(ass.contains("KTV_Male"));
        assert!(ass.contains("KTV_Ruby"));
        assert!(ass.contains("KTV_Translation"));
        assert!(ass.contains("KTV_Countdown"));
        assert!(ass.contains("● ● ● ●"));
        assert!(ass.contains("{\\kf30}{\\kf50}今"));
    }

    #[test]
    fn test_compile_ass_multi_layer_glow_inner_stroke_and_wipe_styles() {
        let mut proj = SongProject::default();
        proj.style_preset.glow_radius = 12.0;
        proj.style_preset.inner_stroke_width = 2.0;
        proj.style_preset.wipe_style = "outline_sweep".to_string();
        proj.lines.push(LyricLine {
            line_id: "L001".to_string(),
            role: SingerRole::Female,
            layout_slot: "auto".to_string(),
            start_ms: 1000,
            end_ms: 1800,
            pre_roll_ms: 500,
            post_roll_ms: 200,
            countdown_dots: false,
            translation_text: None,
            tokens: vec![LyricToken {
                token_id: "T001".to_string(),
                text: "爱".to_string(),
                ruby: None,
                lang: "zh".to_string(),
                start_ms: 1000,
                end_ms: 1800,
                confidence: 0.98,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            }],
        });

        let ass_ko = compile_ass(&proj);
        assert!(ass_ko.contains("Style: KTV_Glow"));
        assert!(ass_ko.contains("Style: KTV_InnerStroke"));
        assert!(ass_ko.contains("\\blur6.6"));
        assert!(ass_ko.contains("{\\ko80}爱"));

        proj.style_preset.wipe_style = "hard_clip".to_string();
        let ass_k = compile_ass(&proj);
        assert!(ass_k.contains("{\\k80}爱"));
    }

    #[test]
    fn test_compile_ass_custom_transitions_and_volume_bars_indicator() {
        let mut proj = SongProject::default();
        proj.bpm = 120.0;
        proj.style_preset.transition.in_effect.effect_type = "slide_up".to_string();
        proj.style_preset.transition.in_effect.blur_strength = 4.5;
        proj.style_preset.transition.in_effect.letter_spacing_delta = 6.0;
        proj.style_preset.transition.in_effect.duration_ms = 450;
        proj.style_preset.indicator.indicator_type = "volume_bars".to_string();
        proj.style_preset.indicator.countdown_mode = "overlay_sweep".to_string();
        proj.style_preset.indicator.count = 3;
        proj.style_preset.indicator.show_on_new_paragraph = true;
        proj.style_preset.indicator.paragraph_gap_threshold_ms = 3000;

        proj.lines.push(LyricLine {
            line_id: "L001".to_string(),
            role: SingerRole::Default,
            layout_slot: "auto".to_string(),
            start_ms: 4500,
            end_ms: 5200,
            pre_roll_ms: 1000,
            post_roll_ms: 300,
            countdown_dots: true,
            translation_text: None,
            tokens: vec![LyricToken {
                token_id: "T001".to_string(),
                text: "天".to_string(),
                ruby: None,
                lang: "zh".to_string(),
                start_ms: 4500,
                end_ms: 5200,
                confidence: 0.99,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            }],
        });

        let ass = compile_ass(&proj);
        assert!(ass.contains("\\move("));
        assert!(ass.contains("\\blur4.5"));
        assert!(ass.contains("\\fsp8.0"));
        assert!(ass.contains("\\fad(450,350)"));
        assert!(ass.contains("▮"));
        assert!(ass.contains(&hex_to_ass_color(&proj.style_preset.indicator.overlay_fill_color)));
    }

    #[test]
    fn test_compile_ass_static_ruby_and_rtl_indicator() {
        let mut proj = SongProject::default();
        proj.bpm = 120.0;
        proj.style_preset.ruby.enabled = true;
        proj.style_preset.ruby.animate = false;
        proj.style_preset.indicator.indicator_type = "dots".to_string();
        proj.style_preset.indicator.countdown_mode = "overlay_sweep".to_string();
        proj.style_preset.indicator.direction = "rtl".to_string();
        proj.style_preset.indicator.count = 3;
        proj.lines.push(LyricLine {
            line_id: "L001".to_string(),
            role: SingerRole::Default,
            layout_slot: "auto".to_string(),
            start_ms: 4000,
            end_ms: 5000,
            pre_roll_ms: 500,
            post_roll_ms: 200,
            countdown_dots: true,
            translation_text: None,
            tokens: vec![LyricToken {
                token_id: "T001".to_string(),
                text: "海".to_string(),
                ruby: Some("hoi2".to_string()),
                lang: "yue".to_string(),
                start_ms: 4000,
                end_ms: 5000,
                confidence: 0.99,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            }],
        });

        let ass = compile_ass(&proj);
        let ruby_line = ass
            .lines()
            .find(|l| l.contains(",KTV_Ruby,"))
            .expect("missing KTV_Ruby dialogue line");
        assert!(ruby_line.contains("hoi2"));
        assert!(!ruby_line.contains("\\kf"));
        assert!(!ruby_line.contains("\\fad"));

        let fill_c = hex_to_ass_color(&proj.style_preset.indicator.fill_color);
        let ov_c = hex_to_ass_color(&proj.style_preset.indicator.overlay_fill_color);
        let first_cd = ass
            .lines()
            .find(|l| l.contains(",KTV_Countdown,"))
            .expect("missing KTV_Countdown dialogue line");
        // In RTL step 0 of 3, leftmost two dots use fill_color and rightmost dot uses overlay_fill_color
        assert!(first_cd.contains(&format!("{{\\1c{fill_c}}}● {{\\1c{fill_c}}}● {{\\1c{ov_c}}}●")));
    }

    #[test]
    fn test_compile_ass_indicator_default_align_left_across_layouts() {
        let make_line = |idx: usize, start_ms: u64, end_ms: u64| LyricLine {
            line_id: format!("L{idx:03}"),
            role: SingerRole::Default,
            layout_slot: "auto".to_string(),
            start_ms,
            end_ms,
            pre_roll_ms: 500,
            post_roll_ms: 200,
            countdown_dots: true,
            translation_text: None,
            tokens: vec![LyricToken {
                token_id: format!("T{idx:03}"),
                text: "I heard that you're settled down".to_string(),
                ruby: None,
                lang: "en".to_string(),
                start_ms,
                end_ms,
                confidence: 0.99,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            }],
        };

        let extract_first_pos_x = |ass: &str, idx_from_start: usize| -> (String, i32) {
            let line = ass
                .lines()
                .filter(|l| l.contains(",KTV_Countdown,"))
                .nth(idx_from_start)
                .expect("missing KTV_Countdown line");
            assert!(line.contains("\\an1\\pos("), "Expected \\an1 in {line}");
            let pos_part = line.split("\\pos(").nth(1).unwrap().split(')').next().unwrap();
            let x: i32 = pos_part.split(',').next().unwrap().parse().unwrap();
            (line.to_string(), x)
        };

        // 1. DualAlternating: slot 0 at safe_margin_h, slot 1 left-aligned (< width - safe_margin_h)
        let mut proj_dual = SongProject::default();
        proj_dual.bpm = 120.0;
        proj_dual.style_preset.layout_mode = LayoutMode::DualAlternating;
        proj_dual.style_preset.indicator.align = "left".to_string();
        proj_dual.style_preset.indicator.count = 1;
        proj_dual.style_preset.indicator.show_on_new_paragraph = true;
        proj_dual.style_preset.indicator.paragraph_gap_threshold_ms = 4000;
        proj_dual.lines.push(make_line(1, 3000, 4000));
        proj_dual.lines.push(make_line(2, 10000, 11000));
        let ass_dual = compile_ass(&proj_dual);
        let (_, x0) = extract_first_pos_x(&ass_dual, 0);
        let (_, x1) = extract_first_pos_x(&ass_dual, 1);
        assert_eq!(x0, proj_dual.style_preset.safe_margin_h as i32);
        assert!(
            x1 < (proj_dual.style_preset.video_width - proj_dual.style_preset.safe_margin_h) as i32,
            "Slot 1 left-aligned indicator x={x1} should be left of right margin"
        );

        // 2. SingleLine and VerticalStack: centered line -> indicator anchored at line's left edge (< video_width / 2)
        for mode in [LayoutMode::SingleLine, LayoutMode::VerticalStack] {
            let mut proj = SongProject::default();
            proj.bpm = 120.0;
            proj.style_preset.layout_mode = mode;
            proj.style_preset.indicator.align = "left".to_string();
            proj.style_preset.indicator.count = 1;
            proj.lines.push(make_line(1, 3000, 4000));
            let ass = compile_ass(&proj);
            let (_, x_left) = extract_first_pos_x(&ass, 0);
            assert!(
                x_left < (proj.style_preset.video_width / 2) as i32,
                "Centered line left-aligned indicator x={x_left} must sit left of center"
            );
        }
    }
}
