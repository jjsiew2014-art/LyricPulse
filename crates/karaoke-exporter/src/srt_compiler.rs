use karaoke_core::SongProject;

/// Formats milliseconds as SRT timestamp `HH:MM:SS,mmm`.
pub fn format_srt_time(ms: u64) -> String {
    let millis = ms % 1000;
    let total_sec = ms / 1000;
    let sec = total_sec % 60;
    let total_min = total_sec / 60;
    let min = total_min % 60;
    let hour = total_min / 60;
    format!("{hour:02}:{min:02}:{sec:02},{millis:03}")
}

/// Formats milliseconds as LRC timestamp `mm:ss.xx`.
pub fn format_lrc_time(ms: u64) -> String {
    let cs = ((ms + 5) / 10) % 100;
    let total_sec = (ms + 5) / 1000;
    let sec = total_sec % 60;
    let min = total_sec / 60;
    format!("{min:02}:{sec:02}.{cs:02}")
}

/// Compiles standard sentence-level `.srt` subtitles (with optional translation line).
pub fn compile_srt(project: &SongProject) -> String {
    let mut out = String::new();
    for (idx, line) in project.lines.iter().enumerate() {
        let num = idx + 1;
        let text = line.exact_text();
        out.push_str(&format!(
            "{num}\n{} --> {}\n{text}\n",
            format_srt_time(line.start_ms),
            format_srt_time(line.end_ms)
        ));
        if project.style_preset.show_translation {
            if let Some(ref trans) = line.translation_text {
                if !trans.trim().is_empty() {
                    out.push_str(&format!("{}\n", trans.trim()));
                }
            }
        }
        out.push('\n');
    }
    out
}

/// Compiles Enhanced LRC (`.elrc`) containing per-character/word `<mm:ss.xx>` timestamps.
pub fn compile_elrc(project: &SongProject) -> String {
    let mut out = String::new();
    out.push_str(&format!("[ti:{}]\n", project.title));
    out.push_str(&format!("[ar:{}]\n", project.artist));
    out.push_str("[by:LyricPulse]\n");

    for line in &project.lines {
        out.push_str(&format!("[{}]", format_lrc_time(line.start_ms)));
        for tok in &line.tokens {
            out.push_str(&format!("<{}>{}", format_lrc_time(tok.start_ms), tok.text));
        }
        out.push_str(&format!("<{}>\n", format_lrc_time(line.end_ms)));
    }
    out
}
