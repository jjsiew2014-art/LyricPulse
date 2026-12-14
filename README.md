<p align="center">
  <img src="./LyricPulse_logo.png" alt="LyricPulse Logo" width="96" />
</p>

<h1 align="center">LyricPulse</h1>

<p align="center">
  <strong>AI-Assisted Desktop Karaoke Subtitle Studio for KTV Creators</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v0.1.0-2D8CFF?style=flat-square" alt="Version v0.1.0" />
  <img src="https://img.shields.io/badge/License-GPL--3.0-green?style=flat-square" alt="License GPL-3.0" />
  <img src="https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20macOS%20Apple%20Silicon-informational?style=flat-square" alt="Platforms" />
</p>

<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

---

**LyricPulse** is a dedicated desktop studio designed to make professional, broadcast-ready word-by-word karaoke subtitles fast and enjoyable. Whether you are producing a single KTV music video or managing multi-language karaoke editions (such as Mandarin, Cantonese, Pinyin/Zhuyin, and bilingual translations) on the same video, LyricPulse brings AI lyric timing, an intuitive editing timeline, real-time visual styling, and one-click video export into one unified workspace.

<p align="center">
  <img src="./MainScreen_Screenshot.png" alt="LyricPulse Main Workspace" width="100%" />
</p>

---

## Key Features

### 1. Smart AI Lyrics Sync (Runs Locally)
- **Vocal Isolation:** Automatically separates singing vocals from background music so timing stays accurate even on loud or heavily arranged tracks—and gives you an instrumental track ready for KTV export.
- **Exact-Text Forced Alignment:** Import your official lyrics and let AI match every character or word to the singer's voice without changing a single word or punctuation mark.
- **Speech-to-Lyrics Transcription:** Don't have a lyric sheet? Let AI listen to the song and draft timed lyrics automatically (supports Mandarin, Cantonese, English, Malay, and mixed-language songs).
- **Natural Singing Sustain:** Automatically extends held notes at the end of phrases so the karaoke highlight doesn't cut off early.
- **Contextual Proofreading Queue:** Low-confidence words are highlighted directly inside full lyric sentences with one-click preview, single-line re-alignment, and instant "Mark Verified" actions.

### 2. Multi-Track NLE Timeline & Effortless Timing
- **Up to 5 Subtitle Tracks:** Import multiple subtitle files or paste lyrics directly to create separate tracks on the same timeline—ideal for producing Standard Chinese, Phonetic-only, Cantonese, and bilingual versions for one video.
- **Cross-Track Timing Sync:** Finish fine-tuning the karaoke timing on one track and apply that timing directly to your other subtitle tracks with a single click.
- **Visual Audio Guides:** View the vocal waveform or frequency view right behind your lyric blocks while scrubbing in real time.
- **Smart Edge Dragging:** Dragging the border between two words smoothly adjusts both neighbors together so lyrics stay seamless (hold `Alt` to adjust a single word independently, or `Shift` to slide an entire phrase).
- **Slow-Motion Tap-to-Sync:** Play the song at `0.5×`, `0.75×`, or `1.0×` speed (with natural pitch) and tap along to the beat to time lyrics by hand whenever you want total creative control.
- **Clean Inline Editing:** Double-click any lyric line to edit plain text naturally—character and word timings are automatically preserved.

### 3. Broadcast-Ready KTV Styling & Real-Time Preview
- **Smooth Karaoke Sweep:** Soft-edged gradient color wipe with optional leading-edge glow and beat sparkle effects.
- **Flexible Layouts:** Single-line, alternating two-line (classic KTV top/bottom), or stacked two-line layouts, plus toggleable broadcast Title-Safe guides directly under the video preview.
- **Intro & Interlude Countdown Dots:** Automatic countdown indicators (`● ● ● ●`) before the singer enters.
- **Duet & Vocal Role Colors:** Built-in role tags (`[Male]`, `[Female]`, `[All]`) with distinct color palettes so duet singers always know when to sing.
- **Phonetic Ruby & Bilingual Subtitles:** Built-in Mandarin Pinyin, Taiwan Zhuyin (horizontal or vertical), Cantonese Jyutping, and a secondary translation line.
- **Reusable Style Presets:** Save, duplicate, and share `.kstyle` style templates, and apply them to a single line or the entire song.

### 4. Flexible Render & Export
- **Burn-in KTV Music Video (`.mp4` / `.mov`):** Combine your background video, karaoke subtitles, and audio—including **dual-track KTV audio (Original Vocals + Instrumental)** for switching vocals on and off.
- **Transparent Overlay Video (Alpha Channel):** Export clean, transparent-background karaoke overlays (`ProRes 4444`, `HEVC Alpha`, `VP9 Alpha`, or `QuickTime RLE`) ready to drop straight into Premiere Pro, DaVinci Resolve, or Final Cut Pro.
- **Subtitle Files:** Export `.ASS` (with full karaoke sweep, duet styles, countdown dots, and phonetics), `.SRT`, `.LRC`, and word-timed `.ELRC`.
- **Portable Projects:** Save everything in a `.kproj` project file or package all linked media into a single `.kpack` archive for easy backup and transfer.

---

## How to Make Karaoke Subtitles (Workflow)

1. **Import Your Media** — Drag and drop your music video or audio file into the left Media panel.
2. **Add Lyrics** — Import an existing lyric/subtitle file (`.txt`, `.lrc`, `.srt`, `.ass`) or paste lyrics directly. Need multiple editions? Add up to 5 subtitle tracks.
3. **Sync Timing (AI or Manual)**
   - *With AI:* Open the **AI Lyrics Sync** tab and click **Align Full Song** (or **Transcribe Lyrics** if starting from scratch).
   - *Manual:* Use **Tap-to-Sync** at slow speed or drag word blocks directly on the timeline.
4. **Quick Proofread & Fine-Tune** — Jump through highlighted words in the Proofreading Queue, adjust any word boundary on the timeline, and optionally sync the finished timing across your other subtitle tracks.
5. **Style Your Subtitles** — Open **Subtitle Style** on the right to choose fonts, sweep colors, outlines, countdown dots, duet roles, or phonetic guides, and preview everything live.
6. **Export** — Switch to **Render & Export**, choose **Burn-in Video**, **Alpha Video**, or **Subtitles**, and click **Start Render & Export**.

---

## System Requirements

LyricPulse works completely offline after setup. Hardware requirements depend on whether you use local AI features or edit/time manually.

### Scenario A: Without AI Features (Manual Timing, Tap-to-Sync, Styling & Export)

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 (64-bit) / macOS 13 (Apple Silicon) | Windows 11 (64-bit) / macOS 14+ (Apple Silicon) |
| **Processor (CPU)** | 4-core modern CPU (Intel i5 / AMD Ryzen 5 / Apple M1) | 6-core+ CPU (Intel i5/i7 / Ryzen 5/7 / Apple M1/M2/M3) |
| **Memory (RAM)** | 8 GB | 16 GB |
| **Graphics (GPU)** | Integrated graphics (OpenGL / Metal capable) | Hardware video encoder (NVIDIA NVENC / Intel Quick Sync / Apple Silicon) |
| **Storage** | 2 GB free disk space (plus space for your videos) | 5 GB+ SSD free space |

### Scenario B: With AI Features (Vocal Separation, Forced Alignment & Speech-to-Lyrics)

> **Note:** AI models are **not** included in the installer. The first time you enable an AI feature, you can download only the models you need inside the in-app Model Manager (typically ~0.5 GB – 3.5 GB depending on selected models). Once downloaded, all AI processing runs locally on your computer.

| Component | Minimum (CPU Mode) | Recommended (Fast AI Processing) |
| :--- | :--- | :--- |
| **OS** | Windows 10 (64-bit) / macOS 13 (Apple Silicon) | Windows 11 (64-bit) / macOS 14+ (Apple Silicon) |
| **Processor (CPU)** | 4-core CPU (processing takes longer on CPU) | 8-core+ CPU or Apple Silicon (M1 / M2 / M3 / M4) |
| **Memory (RAM)** | 16 GB | 16 GB – 32 GB |
| **Graphics (GPU)** | Not required (runs on CPU) | **Windows:** NVIDIA GPU with 6 GB+ VRAM (CUDA)<br>**macOS:** Apple Silicon unified memory (16 GB+) |
| **Storage** | 6 GB free disk space | 10 GB+ SSD free space |

---

## Copyright & License Notice

- **Source Code (`GPL-3.0`):** LyricPulse is free and open-source software licensed under the **GNU General Public License v3.0** (`GPL-3.0`). See [`LICENSE`](./LICENSE) for full terms. You are free to use, study, modify, and redistribute the source code under the terms of the GPL-3.0.
- **Bundled Third-Party Components:** Official installers include third-party runtime components such as **FFmpeg / FFprobe** (`GPL-3.0`), **PySide6 / Qt** (`LGPL-3.0 / GPL-3.0`), **Noto Sans CJK** (`OFL-1.1`), and permissive open-source libraries. Full attributions and source correspondence details are listed in [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).
- **External AI Model Weights (Not Bundled):** This repository and its binary installers **do not** include or redistribute any third-party AI model weights. Optional AI models are downloaded separately by the user directly from their upstream providers and remain strictly governed by their respective licenses (including non-commercial `CC-BY-NC-4.0` licenses on certain alignment models). Please review [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) before using external AI models for commercial work.

© 2026 LyricPulse Contributors (`jjsiew2014-art`).
