use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use thiserror::Error;

use crate::models::{
    AudioTrack, KaraokeStylePreset, LyricLine, LyricToken, SingerRole, SongProject,
    SubCurveSegment, SubtitleTrack, TokenStatus, MAX_SUBTITLE_TRACKS,
};

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Entity not found: {0}")]
    NotFound(String),
    #[error("Invalid operation: {0}")]
    InvalidOp(String),
}

pub type CoreResult<T> = Result<T, CoreError>;

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn role_to_str(role: SingerRole) -> &'static str {
    match role {
        SingerRole::Default => "default",
        SingerRole::Male => "male",
        SingerRole::Female => "female",
        SingerRole::Chorus => "chorus",
    }
}

fn str_to_role(s: &str) -> SingerRole {
    match s {
        "male" => SingerRole::Male,
        "female" => SingerRole::Female,
        "chorus" => SingerRole::Chorus,
        _ => SingerRole::Default,
    }
}

fn status_to_str(status: TokenStatus) -> &'static str {
    match status {
        TokenStatus::Verified => "verified",
        TokenStatus::NeedsReview => "needs_review",
        TokenStatus::LowConfidence => "low_confidence",
    }
}

fn str_to_status(s: &str) -> TokenStatus {
    match s {
        "needs_review" => TokenStatus::NeedsReview,
        "low_confidence" => TokenStatus::LowConfidence,
        _ => TokenStatus::Verified,
    }
}

/// SQLite-backed project database with WAL mode for zero-lag auto-save and crash recovery.
pub struct ProjectDatabase {
    conn: Connection,
}

impl ProjectDatabase {
    /// Opens or creates a `.kproj` SQLite database and initializes schema tables.
    pub fn open(path: &str) -> CoreResult<Self> {
        let conn = if path == ":memory:" {
            Connection::open_in_memory()?
        } else {
            Connection::open(path)?
        };

        // Enable WAL mode for fast concurrent reads and crash-safe transactional writes.
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS project_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                project_version TEXT NOT NULL,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                audio_path TEXT NOT NULL,
                vocal_stem_path TEXT,
                background_media_path TEXT,
                instrumental_audio_path TEXT,
                sample_rate INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                bpm REAL NOT NULL,
                updated_at INTEGER NOT NULL,
                source_media_path TEXT,
                line_style_overrides_json TEXT NOT NULL DEFAULT '{}',
                audio_tracks_json TEXT NOT NULL DEFAULT '[]',
                subtitle_tracks_json TEXT NOT NULL DEFAULT '[]',
                active_subtitle_track_id TEXT
            );
            CREATE TABLE IF NOT EXISTS style_presets (
                preset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS lyric_lines (
                line_id TEXT PRIMARY KEY,
                seq_index INTEGER NOT NULL,
                role TEXT NOT NULL,
                layout_slot TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                pre_roll_ms INTEGER NOT NULL,
                post_roll_ms INTEGER NOT NULL,
                countdown_dots INTEGER NOT NULL,
                translation_text TEXT
            );
            CREATE TABLE IF NOT EXISTS lyric_tokens (
                token_id TEXT PRIMARY KEY,
                line_id TEXT NOT NULL,
                seq_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                ruby TEXT,
                lang TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                review_reason TEXT,
                sub_curves_json TEXT NOT NULL,
                FOREIGN KEY(line_id) REFERENCES lyric_lines(line_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_tokens_line ON lyric_tokens(line_id, seq_index);
            CREATE TABLE IF NOT EXISTS undo_redo_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                action_name TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;

        // Additive, transactional migration: old projects and undo snapshots remain usable.
        let tx = conn.unchecked_transaction()?;
        let columns = {
            let mut stmt = tx.prepare("PRAGMA table_info(project_meta)")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        if !columns.iter().any(|name| name == "source_media_path") {
            tx.execute("ALTER TABLE project_meta ADD COLUMN source_media_path TEXT", [])?;
        }
        if !columns.iter().any(|name| name == "line_style_overrides_json") {
            tx.execute(
                "ALTER TABLE project_meta ADD COLUMN line_style_overrides_json TEXT NOT NULL DEFAULT '{}'",
                [],
            )?;
        }
        if !columns.iter().any(|name| name == "audio_tracks_json") {
            tx.execute(
                "ALTER TABLE project_meta ADD COLUMN audio_tracks_json TEXT NOT NULL DEFAULT '[]'",
                [],
            )?;
        }
        if !columns.iter().any(|name| name == "subtitle_tracks_json") {
            tx.execute(
                "ALTER TABLE project_meta ADD COLUMN subtitle_tracks_json TEXT NOT NULL DEFAULT '[]'",
                [],
            )?;
        }
        if !columns.iter().any(|name| name == "active_subtitle_track_id") {
            tx.execute(
                "ALTER TABLE project_meta ADD COLUMN active_subtitle_track_id TEXT",
                [],
            )?;
        }
        tx.commit()?;

        Ok(Self { conn })
    }

    fn get_undo_cursor(&self) -> CoreResult<i64> {
        let val: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM app_state WHERE key = 'undo_cursor'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0))
    }

    fn write_project_tables(tx: &rusqlite::Transaction<'_>, project: &SongProject) -> CoreResult<()> {
        tx.execute(
            "INSERT INTO project_meta (
                id, project_version, title, artist, audio_path, vocal_stem_path,
                background_media_path, instrumental_audio_path, sample_rate,
                duration_ms, bpm, updated_at, source_media_path, line_style_overrides_json,
                audio_tracks_json, subtitle_tracks_json, active_subtitle_track_id
            ) VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
            ON CONFLICT(id) DO UPDATE SET
                project_version = excluded.project_version,
                title = excluded.title,
                artist = excluded.artist,
                audio_path = excluded.audio_path,
                vocal_stem_path = excluded.vocal_stem_path,
                background_media_path = excluded.background_media_path,
                instrumental_audio_path = excluded.instrumental_audio_path,
                sample_rate = excluded.sample_rate,
                duration_ms = excluded.duration_ms,
                bpm = excluded.bpm,
                updated_at = excluded.updated_at,
                source_media_path = excluded.source_media_path,
                line_style_overrides_json = excluded.line_style_overrides_json,
                audio_tracks_json = excluded.audio_tracks_json,
                subtitle_tracks_json = excluded.subtitle_tracks_json,
                active_subtitle_track_id = excluded.active_subtitle_track_id",
            params![
                project.project_version,
                project.title,
                project.artist,
                project.audio_path,
                project.vocal_stem_path,
                project.background_media_path,
                project.instrumental_audio_path,
                project.sample_rate as i64,
                project.duration_ms as i64,
                project.bpm as f64,
                now_unix_ms(),
                project.source_media_path,
                serde_json::to_string(&project.line_style_overrides)?,
                serde_json::to_string(&project.audio_tracks)?,
                serde_json::to_string(&project.subtitle_tracks)?,
                project.active_subtitle_track_id
            ],
        )?;

        let preset_json = serde_json::to_string(&project.style_preset)?;
        tx.execute("UPDATE style_presets SET is_active = 0", [])?;
        tx.execute(
            "INSERT INTO style_presets (preset_id, name, payload_json, is_active)
             VALUES (?1, ?2, ?3, 1)
             ON CONFLICT(preset_id) DO UPDATE SET
                name = excluded.name,
                payload_json = excluded.payload_json,
                is_active = 1",
            params![
                project.style_preset.preset_id,
                project.style_preset.name,
                preset_json
            ],
        )?;

        tx.execute("DELETE FROM lyric_tokens", [])?;
        tx.execute("DELETE FROM lyric_lines", [])?;

        let mut insert_line = tx.prepare(
            "INSERT INTO lyric_lines (
                line_id, seq_index, role, layout_slot, start_ms, end_ms,
                pre_roll_ms, post_roll_ms, countdown_dots, translation_text
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        let mut insert_token = tx.prepare(
            "INSERT INTO lyric_tokens (
                token_id, line_id, seq_index, text, ruby, lang, start_ms, end_ms,
                confidence, status, review_reason, sub_curves_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )?;

        for (line_idx, line) in project.lines.iter().enumerate() {
            insert_line.execute(params![
                line.line_id,
                line_idx as i64,
                role_to_str(line.role),
                line.layout_slot,
                line.start_ms as i64,
                line.end_ms as i64,
                line.pre_roll_ms as i64,
                line.post_roll_ms as i64,
                if line.countdown_dots { 1 } else { 0 },
                line.translation_text,
            ])?;

            for (tok_idx, tok) in line.tokens.iter().enumerate() {
                let sub_json = serde_json::to_string(&tok.sub_curves)?;
                insert_token.execute(params![
                    tok.token_id,
                    line.line_id,
                    tok_idx as i64,
                    tok.text,
                    tok.ruby,
                    tok.lang,
                    tok.start_ms as i64,
                    tok.end_ms as i64,
                    tok.confidence as f64,
                    status_to_str(tok.status),
                    tok.review_reason,
                    sub_json,
                ])?;
            }
        }
        Ok(())
    }

    /// Saves the full project in a single ACID SQLite transaction.
    pub fn save_project(
        &mut self,
        project: &SongProject,
        action_name: &str,
        push_undo: bool,
    ) -> CoreResult<()> {
        let mut normalized = project.clone();
        normalized.sync_active_subtitle_track();
        let cursor = self.get_undo_cursor()?;
        let snapshot_json = if push_undo {
            Some(serde_json::to_string(&normalized)?)
        } else {
            None
        };

        let tx = self.conn.transaction()?;
        Self::write_project_tables(&tx, &normalized)?;

        if let Some(snap) = snapshot_json {
            tx.execute(
                "DELETE FROM undo_redo_log WHERE seq > ?1",
                params![cursor],
            )?;
            tx.execute(
                "INSERT INTO undo_redo_log (action_name, snapshot_json, created_at)
                 VALUES (?1, ?2, ?3)",
                params![action_name, snap, now_unix_ms()],
            )?;
            let new_seq = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO app_state (key, value) VALUES ('undo_cursor', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![new_seq.to_string()],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Ensures a baseline snapshot exists in `undo_redo_log` before applying a mutation.
    fn ensure_baseline_snapshot(&mut self, current: &SongProject) -> CoreResult<()> {
        let count: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM undo_redo_log", [], |r| r.get(0))?;
        if count == 0 {
            let snap = serde_json::to_string(current)?;
            let tx = self.conn.transaction()?;
            tx.execute(
                "INSERT INTO undo_redo_log (action_name, snapshot_json, created_at)
                 VALUES ('baseline', ?1, ?2)",
                params![snap, now_unix_ms()],
            )?;
            let seq = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO app_state (key, value) VALUES ('undo_cursor', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![seq.to_string()],
            )?;
            tx.commit()?;
        }
        Ok(())
    }

    /// Loads the current active project from SQLite.
    pub fn load_project(&self) -> CoreResult<SongProject> {
        let meta_row: Option<(
            String,
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            i64,
            i64,
            f64,
            Option<String>,
            String,
            String,
            String,
            Option<String>,
        )> = self
            .conn
            .query_row(
                "SELECT project_version, title, artist, audio_path, vocal_stem_path,
                        background_media_path, instrumental_audio_path, sample_rate,
                        duration_ms, bpm, source_media_path, line_style_overrides_json,
                        audio_tracks_json, subtitle_tracks_json, active_subtitle_track_id
                 FROM project_meta WHERE id = 1",
                [],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                        row.get(7)?,
                        row.get(8)?,
                        row.get(9)?,
                        row.get(10)?,
                        row.get(11)?,
                        row.get(12)?,
                        row.get(13)?,
                        row.get(14)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            project_version,
            title,
            artist,
            audio_path,
            vocal_stem_path,
            background_media_path,
            instrumental_audio_path,
            sample_rate,
            duration_ms,
            bpm,
            source_media_path,
            line_style_overrides_json,
            audio_tracks_json,
            subtitle_tracks_json,
            active_subtitle_track_id,
        )) = meta_row
        else {
            return Err(CoreError::NotFound("No project saved in database".to_string()));
        };

        let preset_json: Option<String> = self
            .conn
            .query_row(
                "SELECT payload_json FROM style_presets WHERE is_active = 1 LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
        let style_preset: KaraokeStylePreset = match preset_json {
            Some(j) => serde_json::from_str(&j)?,
            None => KaraokeStylePreset::default(),
        };

        let mut line_stmt = self.conn.prepare(
            "SELECT line_id, role, layout_slot, start_ms, end_ms,
                    pre_roll_ms, post_roll_ms, countdown_dots, translation_text
             FROM lyric_lines ORDER BY seq_index ASC",
        )?;
        let mut token_stmt = self.conn.prepare(
            "SELECT token_id, text, ruby, lang, start_ms, end_ms,
                    confidence, status, review_reason, sub_curves_json
             FROM lyric_tokens WHERE line_id = ?1 ORDER BY seq_index ASC",
        )?;

        let line_rows = line_stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, i64>(7)?,
                row.get::<_, Option<String>>(8)?,
            ))
        })?;

        let mut lines = Vec::new();
        for line_res in line_rows {
            let (
                line_id,
                role_s,
                layout_slot,
                start_ms,
                end_ms,
                pre_roll_ms,
                post_roll_ms,
                countdown_dots,
                translation_text,
            ) = line_res?;

            let token_rows = token_stmt.query_map(params![&line_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, f64>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, Option<String>>(8)?,
                    row.get::<_, String>(9)?,
                ))
            })?;

            let mut tokens = Vec::new();
            for tok_res in token_rows {
                let (
                    token_id,
                    text,
                    ruby,
                    lang,
                    t_start,
                    t_end,
                    confidence,
                    status_s,
                    review_reason,
                    sub_json,
                ) = tok_res?;
                let sub_curves: Vec<SubCurveSegment> = serde_json::from_str(&sub_json)?;
                tokens.push(LyricToken {
                    token_id,
                    text,
                    ruby,
                    lang,
                    start_ms: t_start.max(0) as u64,
                    end_ms: t_end.max(0) as u64,
                    confidence: confidence as f32,
                    status: str_to_status(&status_s),
                    review_reason,
                    sub_curves,
                });
            }

            lines.push(LyricLine {
                line_id,
                role: str_to_role(&role_s),
                layout_slot,
                start_ms: start_ms.max(0) as u64,
                end_ms: end_ms.max(0) as u64,
                pre_roll_ms: pre_roll_ms.max(0) as u64,
                post_roll_ms: post_roll_ms.max(0) as u64,
                countdown_dots: countdown_dots != 0,
                translation_text,
                tokens,
            });
        }

        let audio_tracks: Vec<AudioTrack> = serde_json::from_str(&audio_tracks_json).unwrap_or_default();
        let mut subtitle_tracks: Vec<SubtitleTrack> =
            serde_json::from_str(&subtitle_tracks_json).unwrap_or_default();
        if subtitle_tracks.len() > MAX_SUBTITLE_TRACKS {
            subtitle_tracks.truncate(MAX_SUBTITLE_TRACKS);
        }

        Ok(SongProject {
            project_version,
            title,
            artist,
            audio_path,
            source_media_path,
            vocal_stem_path,
            background_media_path,
            instrumental_audio_path,
            sample_rate: sample_rate.max(8000) as u32,
            duration_ms: duration_ms.max(0) as u64,
            bpm: bpm as f32,
            style_preset,
            line_style_overrides: serde_json::from_str(&line_style_overrides_json)?,
            audio_tracks,
            subtitle_tracks,
            active_subtitle_track_id,
            lines,
        })
    }

    /// Updates a single token's start/end timing and auto-saves with Undo support.
    pub fn update_token_timing(
        &mut self,
        line_id: &str,
        token_id: &str,
        start_ms: u64,
        end_ms: u64,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;
        let tok = line
            .tokens
            .iter_mut()
            .find(|t| t.token_id == token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {token_id}")))?;

        let clamped_end = end_ms.max(start_ms + 20);
        tok.start_ms = start_ms;
        tok.end_ms = clamped_end;
        tok.confidence = 1.0;
        tok.status = TokenStatus::Verified;
        tok.review_reason = None;
        line.recompute_bounds();
        project.sync_active_subtitle_track();

        self.save_project(&project, "update_token_timing", true)?;
        Ok(project)
    }

    /// Magnetic legato drag: shifts shared boundary between two adjacent tokens simultaneously.
    pub fn legato_drag_boundary(
        &mut self,
        line_id: &str,
        left_token_id: &str,
        right_token_id: &str,
        new_boundary_ms: u64,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        let left_idx = line
            .tokens
            .iter()
            .position(|t| t.token_id == left_token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Left token {left_token_id}")))?;
        let right_idx = line
            .tokens
            .iter()
            .position(|t| t.token_id == right_token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Right token {right_token_id}")))?;

        let min_b = line.tokens[left_idx].start_ms + 20;
        let max_b = line.tokens[right_idx].end_ms.saturating_sub(20);
        if max_b < min_b {
            return Err(CoreError::InvalidOp(
                "Tokens too short for legato boundary drag".to_string(),
            ));
        }
        let clamped = new_boundary_ms.clamp(min_b, max_b);

        line.tokens[left_idx].end_ms = clamped;
        line.tokens[left_idx].status = TokenStatus::Verified;
        line.tokens[left_idx].confidence = 1.0;
        line.tokens[left_idx].review_reason = None;

        line.tokens[right_idx].start_ms = clamped;
        line.tokens[right_idx].status = TokenStatus::Verified;
        line.tokens[right_idx].confidence = 1.0;
        line.tokens[right_idx].review_reason = None;

        line.recompute_bounds();
        project.sync_active_subtitle_track();
        self.save_project(&project, "legato_drag_boundary", true)?;
        Ok(project)
    }

    /// Splits a multi-character token into two tokens, or adds intra-character melisma sub-curves.
    pub fn split_token(
        &mut self,
        line_id: &str,
        token_id: &str,
        split_ms: u64,
        split_char_index: Option<usize>,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        let idx = line
            .tokens
            .iter()
            .position(|t| t.token_id == token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {token_id}")))?;

        let orig = line.tokens[idx].clone();
        if split_ms <= orig.start_ms + 10 || split_ms + 10 >= orig.end_ms {
            return Err(CoreError::InvalidOp(
                "split_ms must lie strictly inside token bounds with >=10ms margins".to_string(),
            ));
        }

        let chars: Vec<char> = orig.text.chars().collect();
        if chars.len() > 1 {
            let cut = split_char_index
                .unwrap_or(chars.len() / 2)
                .clamp(1, chars.len() - 1);
            let left_text: String = chars[..cut].iter().collect();
            let right_text: String = chars[cut..].iter().collect();

            let left_tok = LyricToken {
                token_id: format!("{}_a", orig.token_id),
                text: left_text,
                ruby: orig.ruby.clone(),
                lang: orig.lang.clone(),
                start_ms: orig.start_ms,
                end_ms: split_ms,
                confidence: 1.0,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            };
            let right_tok = LyricToken {
                token_id: format!("{}_b", orig.token_id),
                text: right_text,
                ruby: None,
                lang: orig.lang.clone(),
                start_ms: split_ms,
                end_ms: orig.end_ms,
                confidence: 1.0,
                status: TokenStatus::Verified,
                review_reason: None,
                sub_curves: Vec::new(),
            };
            line.tokens.splice(idx..=idx, [left_tok, right_tok]);
        } else {
            // Single character melisma curve split
            let offset = split_ms - orig.start_ms;
            let total = orig.duration_ms();
            let seg1 = SubCurveSegment {
                offset_ms: 0,
                duration_ms: offset,
                weight: 0.5,
            };
            let seg2 = SubCurveSegment {
                offset_ms: offset,
                duration_ms: total.saturating_sub(offset),
                weight: 0.5,
            };
            line.tokens[idx].sub_curves = vec![seg1, seg2];
            line.tokens[idx].status = TokenStatus::Verified;
            line.tokens[idx].confidence = 1.0;
        }

        line.recompute_bounds();
        project.sync_active_subtitle_track();
        self.save_project(&project, "split_token", true)?;
        Ok(project)
    }

    /// Merges two adjacent tokens in a line into a single token.
    pub fn merge_tokens(
        &mut self,
        line_id: &str,
        first_token_id: &str,
        second_token_id: &str,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        let idx1 = line
            .tokens
            .iter()
            .position(|t| t.token_id == first_token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {first_token_id}")))?;
        let idx2 = line
            .tokens
            .iter()
            .position(|t| t.token_id == second_token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {second_token_id}")))?;

        if idx2 != idx1 + 1 {
            return Err(CoreError::InvalidOp(
                "Only adjacent tokens can be merged".to_string(),
            ));
        }

        let first = line.tokens[idx1].clone();
        let second = line.tokens[idx2].clone();
        let merged_text = format!("{}{}", first.text, second.text);
        let merged_ruby = match (&first.ruby, &second.ruby) {
            (Some(a), Some(b)) => Some(format!("{a} {b}")),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };

        let merged = LyricToken {
            token_id: first.token_id,
            text: merged_text,
            ruby: merged_ruby,
            lang: first.lang,
            start_ms: first.start_ms.min(second.start_ms),
            end_ms: first.end_ms.max(second.end_ms),
            confidence: 1.0,
            status: TokenStatus::Verified,
            review_reason: None,
            sub_curves: Vec::new(),
        };

        line.tokens.splice(idx1..=idx2, [merged]);
        line.recompute_bounds();
        project.sync_active_subtitle_track();
        self.save_project(&project, "merge_tokens", true)?;
        Ok(project)
    }

    /// Shifts an entire lyric line and all of its child tokens by `delta_ms`.
    pub fn shift_line_timing(&mut self, line_id: &str, delta_ms: i64) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        let min_start = line
            .tokens
            .first()
            .map(|t| t.start_ms)
            .unwrap_or(line.start_ms);
        let eff_delta = if delta_ms < 0 {
            delta_ms.max(-(min_start as i64))
        } else {
            delta_ms
        };

        if line.tokens.is_empty() {
            line.start_ms = ((line.start_ms as i64) + eff_delta).max(0) as u64;
            line.end_ms = ((line.end_ms as i64) + eff_delta).max((line.start_ms + 20) as i64) as u64;
        } else {
            for tok in &mut line.tokens {
                tok.start_ms = ((tok.start_ms as i64) + eff_delta).max(0) as u64;
                tok.end_ms = ((tok.end_ms as i64) + eff_delta).max((tok.start_ms + 20) as i64) as u64;
            }
            line.recompute_bounds();
        }

        project.sync_active_subtitle_track();
        self.save_project(&project, "shift_line_timing", true)?;
        Ok(project)
    }

    /// Proportionally scales all tokens in a line into `[new_start_ms, new_end_ms]`.
    pub fn scale_line_timing(
        &mut self,
        line_id: &str,
        new_start_ms: u64,
        new_end_ms: u64,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        let min_span = (line.tokens.len().max(1) as u64) * 20;
        let target_end = new_end_ms.max(new_start_ms + min_span);

        if line.tokens.is_empty() {
            line.start_ms = new_start_ms;
            line.end_ms = target_end;
        } else {
            let old_start = line.tokens.first().unwrap().start_ms;
            let old_end = line.tokens.last().unwrap().end_ms.max(old_start + 1);
            let old_span = (old_end - old_start) as f64;
            let new_span = (target_end - new_start_ms) as f64;
            let n = line.tokens.len();

            for i in 0..n {
                let prev_end_ms = if i == 0 {
                    new_start_ms
                } else {
                    line.tokens[i - 1].end_ms
                };
                let t = &mut line.tokens[i];
                let rel_s = (t.start_ms.saturating_sub(old_start) as f64) / old_span;
                let rel_e = (t.end_ms.saturating_sub(old_start) as f64) / old_span;

                let mut s = new_start_ms + (rel_s * new_span).round() as u64;
                let mut e = new_start_ms + (rel_e * new_span).round() as u64;

                let max_allowed_e = target_end.saturating_sub(((n - 1 - i) as u64) * 20);
                s = s.max(prev_end_ms).min(max_allowed_e.saturating_sub(20));
                if i == n - 1 {
                    e = target_end;
                } else {
                    e = e.max(s + 20).min(max_allowed_e);
                }

                t.start_ms = s;
                t.end_ms = e;
                if !t.sub_curves.is_empty() {
                    let dur = e.saturating_sub(s).max(20);
                    Self::normalize_sub_curves(&mut t.sub_curves, dur);
                }
            }
            line.recompute_bounds();
        }

        project.sync_active_subtitle_track();
        self.save_project(&project, "scale_line_timing", true)?;
        Ok(project)
    }

    fn normalize_sub_curves(sub_curves: &mut [SubCurveSegment], total_dur_ms: u64) {
        if sub_curves.is_empty() {
            return;
        }
        let sum_dur: f64 = sub_curves.iter().map(|s| s.duration_ms.max(1) as f64).sum();
        let mut cursor = 0u64;
        let last = sub_curves.len() - 1;
        for (idx, seg) in sub_curves.iter_mut().enumerate() {
            seg.offset_ms = cursor;
            if idx == last {
                seg.duration_ms = total_dur_ms.saturating_sub(cursor).max(5);
            } else {
                let scaled = ((seg.duration_ms.max(1) as f64 / sum_dur) * total_dur_ms as f64).round() as u64;
                let remain = total_dur_ms.saturating_sub(cursor + ((last - idx) as u64) * 5);
                seg.duration_ms = scaled.clamp(5, remain.max(5));
                cursor = cursor.saturating_add(seg.duration_ms);
            }
        }
    }

    /// Updates intra-character melisma `sub_curves` for a token and auto-saves with Undo support.
    pub fn update_token_sub_curves(
        &mut self,
        line_id: &str,
        token_id: &str,
        mut sub_curves: Vec<SubCurveSegment>,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;
        let tok = line
            .tokens
            .iter_mut()
            .find(|t| t.token_id == token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {token_id}")))?;

        let dur = tok.duration_ms().max(20);
        Self::normalize_sub_curves(&mut sub_curves, dur);
        tok.sub_curves = sub_curves;
        tok.status = TokenStatus::Verified;
        tok.confidence = 1.0;
        tok.review_reason = None;

        project.sync_active_subtitle_track();
        self.save_project(&project, "update_token_sub_curves", true)?;
        Ok(project)
    }

    /// Marks a token as verified without altering its timing.
    pub fn mark_token_verified(
        &mut self,
        line_id: &str,
        token_id: &str,
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;
        let tok = line
            .tokens
            .iter_mut()
            .find(|t| t.token_id == token_id)
            .ok_or_else(|| CoreError::NotFound(format!("Token {token_id}")))?;

        tok.status = TokenStatus::Verified;
        tok.confidence = 1.0;
        tok.review_reason = None;

        project.sync_active_subtitle_track();
        self.save_project(&project, "mark_token_verified", true)?;
        Ok(project)
    }

    /// Batch-updates `(token_id, start_ms, end_ms)` for a line re-tapped via Tap-to-Sync in one Undo step.
    pub fn apply_line_tap_timings(
        &mut self,
        line_id: &str,
        timings: &[(String, u64, u64)],
    ) -> CoreResult<SongProject> {
        let mut project = self.load_project()?;
        self.ensure_baseline_snapshot(&project)?;

        let line = project
            .lines
            .iter_mut()
            .find(|l| l.line_id == line_id)
            .ok_or_else(|| CoreError::NotFound(format!("Line {line_id}")))?;

        for (tid, s_ms, e_ms) in timings {
            if let Some(tok) = line.tokens.iter_mut().find(|t| t.token_id == *tid) {
                tok.start_ms = *s_ms;
                tok.end_ms = (*e_ms).max(s_ms + 20);
                tok.status = TokenStatus::Verified;
                tok.confidence = 1.0;
                tok.review_reason = None;
                tok.sub_curves.clear();
            }
        }
        line.recompute_bounds();
        project.sync_active_subtitle_track();

        self.save_project(&project, "apply_line_tap_timings", true)?;
        Ok(project)
    }

    pub fn can_undo(&self) -> CoreResult<bool> {
        let cursor = self.get_undo_cursor()?;
        let prev: Option<i64> = self
            .conn
            .query_row(
                "SELECT MAX(seq) FROM undo_redo_log WHERE seq < ?1",
                params![cursor],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        Ok(prev.is_some())
    }

    pub fn can_redo(&self) -> CoreResult<bool> {
        let cursor = self.get_undo_cursor()?;
        let next: Option<i64> = self
            .conn
            .query_row(
                "SELECT MIN(seq) FROM undo_redo_log WHERE seq > ?1",
                params![cursor],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        Ok(next.is_some())
    }

    /// Reverts the database state to the previous snapshot in `undo_redo_log`.
    pub fn undo(&mut self) -> CoreResult<Option<SongProject>> {
        let cursor = self.get_undo_cursor()?;
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT seq, snapshot_json FROM undo_redo_log
                 WHERE seq < ?1 ORDER BY seq DESC LIMIT 1",
                params![cursor],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        let Some((prev_seq, snapshot_json)) = row else {
            return Ok(None);
        };

        let project: SongProject = serde_json::from_str(&snapshot_json)?;
        let tx = self.conn.transaction()?;
        Self::write_project_tables(&tx, &project)?;
        tx.execute(
            "INSERT INTO app_state (key, value) VALUES ('undo_cursor', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![prev_seq.to_string()],
        )?;
        tx.commit()?;
        Ok(Some(project))
    }

    /// Advances the database state to the next snapshot in `undo_redo_log`.
    pub fn redo(&mut self) -> CoreResult<Option<SongProject>> {
        let cursor = self.get_undo_cursor()?;
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT seq, snapshot_json FROM undo_redo_log
                 WHERE seq > ?1 ORDER BY seq ASC LIMIT 1",
                params![cursor],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        let Some((next_seq, snapshot_json)) = row else {
            return Ok(None);
        };

        let project: SongProject = serde_json::from_str(&snapshot_json)?;
        let tx = self.conn.transaction()?;
        Self::write_project_tables(&tx, &project)?;
        tx.execute(
            "INSERT INTO app_state (key, value) VALUES ('undo_cursor', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![next_seq.to_string()],
        )?;
        tx.commit()?;
        Ok(Some(project))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_project() -> SongProject {
        let mut p = SongProject::default();
        p.title = "海阔天空".to_string();
        p.lines = vec![LyricLine {
            line_id: "L001".to_string(),
            role: SingerRole::Male,
            layout_slot: "auto".to_string(),
            start_ms: 1000,
            end_ms: 2000,
            pre_roll_ms: 1000,
            post_roll_ms: 400,
            countdown_dots: true,
            translation_text: None,
            tokens: vec![
                LyricToken {
                    token_id: "T001".to_string(),
                    text: "今".to_string(),
                    ruby: Some("gam1".to_string()),
                    lang: "yue".to_string(),
                    start_ms: 1000,
                    end_ms: 1500,
                    confidence: 0.9,
                    status: TokenStatus::Verified,
                    review_reason: None,
                    sub_curves: vec![],
                },
                LyricToken {
                    token_id: "T002".to_string(),
                    text: "天".to_string(),
                    ruby: Some("tin1".to_string()),
                    lang: "yue".to_string(),
                    start_ms: 1500,
                    end_ms: 2000,
                    confidence: 0.6,
                    status: TokenStatus::NeedsReview,
                    review_reason: Some("sustained_vowel".to_string()),
                    sub_curves: vec![],
                },
            ],
        }];
        p
    }

    #[test]
    fn test_db_roundtrip_and_undo_redo() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let proj = sample_project();
        db.save_project(&proj, "init", true).unwrap();

        let edited = db
            .legato_drag_boundary("L001", "T001", "T002", 1650)
            .unwrap();
        assert_eq!(edited.lines[0].tokens[0].end_ms, 1650);
        assert_eq!(edited.lines[0].tokens[1].start_ms, 1650);
        assert!(db.can_undo().unwrap());

        let undone = db.undo().unwrap().unwrap();
        assert_eq!(undone.lines[0].tokens[0].end_ms, 1500);
        assert!(db.can_redo().unwrap());

        let redone = db.redo().unwrap().unwrap();
        assert_eq!(redone.lines[0].tokens[0].end_ms, 1650);
    }

    #[test]
    fn test_project_media_and_line_styles_survive_undo_redo() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let mut project = sample_project();
        project.source_media_path = Some("C:\\素材\\原始视频.mov".to_string());
        db.save_project(&project, "baseline", true).unwrap();

        let mut edited = project.clone();
        let override_style = serde_json::json!({
            "font_size": 92,
            "position": {"upper_x": -120.0},
            "future_renderer_option": {"enabled": true}
        });
        edited.line_style_overrides.insert("L001".to_string(), override_style.clone());
        edited.source_media_path = Some("/Users/editor/素材/原始视频.mov".to_string());
        db.save_project(&edited, "apply_style", true).unwrap();
        assert_eq!(db.load_project().unwrap(), edited);
        assert_eq!(db.undo().unwrap().unwrap(), project);
        assert_eq!(db.redo().unwrap().unwrap(), edited);
        assert_eq!(db.load_project().unwrap().line_style_overrides["L001"], override_style);
    }

    #[test]
    fn test_legacy_project_json_uses_compatible_defaults() {
        let mut legacy = serde_json::to_value(sample_project()).unwrap();
        legacy.as_object_mut().unwrap().remove("source_media_path");
        legacy.as_object_mut().unwrap().remove("line_style_overrides");
        let restored: SongProject = serde_json::from_value(legacy).unwrap();
        assert_eq!(restored.source_media_path, None);
        assert!(restored.line_style_overrides.is_empty());
    }

    #[test]
    fn test_failed_save_rolls_back_project_and_history() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let mut project = sample_project();
        project.source_media_path = Some("original.mov".to_string());
        project.line_style_overrides.insert("L001".to_string(), serde_json::json!({"font_size": 80}));
        db.save_project(&project, "baseline", true).unwrap();
        let mut invalid = project.clone();
        invalid.source_media_path = Some("should_not_commit.mov".to_string());
        invalid.lines.push(invalid.lines[0].clone());
        assert!(db.save_project(&invalid, "invalid", true).is_err());
        assert_eq!(db.load_project().unwrap(), project);
        assert!(!db.can_undo().unwrap());
    }

    #[test]
    fn test_phase2_line_shift_scale_subcurves_and_batch_tap() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let proj = sample_project();
        db.save_project(&proj, "init", true).unwrap();

        let shifted = db.shift_line_timing("L001", -250).unwrap();
        assert_eq!(shifted.lines[0].start_ms, 750);
        assert_eq!(shifted.lines[0].end_ms, 1750);

        let scaled = db.scale_line_timing("L001", 1000, 3000).unwrap();
        assert_eq!(scaled.lines[0].start_ms, 1000);
        assert_eq!(scaled.lines[0].end_ms, 3000);
        assert_eq!(scaled.lines[0].tokens[0].end_ms, 2000);

        let sub_proj = db
            .update_token_sub_curves(
                "L001",
                "T002",
                vec![
                    SubCurveSegment {
                        offset_ms: 0,
                        duration_ms: 200,
                        weight: 0.3,
                    },
                    SubCurveSegment {
                        offset_ms: 200,
                        duration_ms: 300,
                        weight: 0.7,
                    },
                ],
            )
            .unwrap();
        let sc = &sub_proj.lines[0].tokens[1].sub_curves;
        assert_eq!(sc.len(), 2);
        assert_eq!(sc[0].duration_ms + sc[1].duration_ms, 1000);

        let verified = db.mark_token_verified("L001", "T002").unwrap();
        assert_eq!(verified.lines[0].tokens[1].status, TokenStatus::Verified);

        let tapped = db
            .apply_line_tap_timings(
                "L001",
                &[
                    ("T001".to_string(), 1100, 1450),
                    ("T002".to_string(), 1450, 2600),
                ],
            )
            .unwrap();
        assert_eq!(tapped.lines[0].start_ms, 1100);
        assert_eq!(tapped.lines[0].end_ms, 2600);
        assert_eq!(tapped.lines[0].tokens[1].status, TokenStatus::Verified);

        let undone = db.undo().unwrap().unwrap();
        assert_eq!(undone.lines[0].end_ms, 3000);
    }

    #[test]
    fn test_audio_tracks_roundtrip_and_undo() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let mut proj = sample_project();
        proj.audio_tracks = vec![
            AudioTrack {
                track_id: "A1".to_string(),
                name: "Master".to_string(),
                role: "master".to_string(),
                file_path: "master.wav".to_string(),
                wav_path: Some("master.wav".to_string()),
                offset_ms: 0,
                offset_samples_44100: None,
                duration_ms: 180000,
                enabled: true,
                solo: false,
                volume: 1.0,
                invert_phase: false,
                locked: true,
                color: Some("#27C46B".to_string()),
                align_confidence: None,
                align_drift_ppm: None,
            },
            AudioTrack {
                track_id: "A2".to_string(),
                name: "Minus-One".to_string(),
                role: "minus_one".to_string(),
                file_path: "minus.wav".to_string(),
                wav_path: Some("minus.wav".to_string()),
                offset_ms: -142,
                offset_samples_44100: Some(-6262),
                duration_ms: 181000,
                enabled: false,
                solo: false,
                volume: 0.92,
                invert_phase: true,
                locked: false,
                color: Some("#38BDF8".to_string()),
                align_confidence: Some(0.95),
                align_drift_ppm: Some(12.5),
            },
        ];
        db.save_project(&proj, "baseline", true).unwrap();
        let loaded = db.load_project().unwrap();
        assert_eq!(loaded.audio_tracks, proj.audio_tracks);

        let mut edited = loaded.clone();
        edited.audio_tracks[1].offset_ms = 250;
        edited.audio_tracks[1].enabled = true;
        db.save_project(&edited, "align", true).unwrap();
        assert_eq!(db.load_project().unwrap().audio_tracks[1].offset_ms, 250);

        let rolled_back = db.undo().unwrap().unwrap();
        assert_eq!(rolled_back.audio_tracks[1].offset_ms, -142);
        assert!(!rolled_back.audio_tracks[1].enabled);
    }

    #[test]
    fn test_subtitle_tracks_persistence_cap_and_active_sync() {
        let mut db = ProjectDatabase::open(":memory:").unwrap();
        let mut proj = sample_project();
        proj.active_subtitle_track_id = Some("S1".to_string());
        proj.subtitle_tracks = (1..=6)
            .map(|i| SubtitleTrack {
                track_id: format!("S{i}"),
                name: format!("Track {i}"),
                kind: if i == 2 {
                    "ruby_only".to_string()
                } else {
                    "standard".to_string()
                },
                lines: proj.lines.clone(),
                ..SubtitleTrack::default()
            })
            .collect();

        db.save_project(&proj, "init_multi_sub", true).unwrap();
        let loaded = db.load_project().unwrap();
        // Enforces MAX_SUBTITLE_TRACKS = 5
        assert_eq!(loaded.subtitle_tracks.len(), MAX_SUBTITLE_TRACKS);
        assert_eq!(loaded.active_subtitle_track_id.as_deref(), Some("S1"));

        // Single-track mutation automatically mirrors back into active subtitle track S1
        let edited = db.update_token_timing("L001", "T001", 1000, 1620).unwrap();
        assert_eq!(edited.lines[0].tokens[0].end_ms, 1620);
        assert_eq!(edited.subtitle_tracks[0].lines[0].tokens[0].end_ms, 1620);
        // S2 remains untouched until propagated
        assert_eq!(edited.subtitle_tracks[1].lines[0].tokens[0].end_ms, 1500);

        let undone = db.undo().unwrap().unwrap();
        assert_eq!(undone.subtitle_tracks[0].lines[0].tokens[0].end_ms, 1500);
    }
}
