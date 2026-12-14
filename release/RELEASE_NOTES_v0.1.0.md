# LyricPulse v0.1.0 Release Notes

---


Welcome to **LyricPulse v0.1.0** — the first public release of our cross-platform desktop karaoke subtitle studio for KTV and lyric video creators.

### Highlights

- **Professional NLE Workspace:** Clean dark editing workspace featuring a Media Pool, Lyrics Editor, real-time Video Preview with toggleable Title-Safe guides, collapsible Subtitle Style Inspector, and a multi-track Timeline.
- **Multi-Track Karaoke Subtitles (Up to 5 Tracks):** Import multiple subtitle files or paste lyrics directly to manage up to 5 tracks on one timeline—ideal for producing Standard Chinese, Cantonese, Phonetic-only, and bilingual editions for the same video. Sync completed word timing from one track to other tracks with one click.
- **Local AI Lyrics Sync:**
  - Built-in vocal separation for cleaner timing and instant KTV instrumental tracks.
  - Exact-text forced alignment that matches every character/word to the singing voice without altering your lyrics.
  - Speech-to-lyrics transcription supporting Mandarin, Cantonese, English, Malay, and mixed-language songs.
  - Natural singing sustain extension and a line-grouped Proofreading Queue with inline highlights, audio preview, single-line re-alignment, and one-click verification.
- **Effortless Manual Timing & Editing:**
  - Waveform and frequency views behind lyric blocks.
  - Magnetic edge dragging (`Alt` to adjust independently, `Shift` to slide a phrase).
  - Slow-motion Tap-to-Sync (`0.5×` / `0.75×` / `1.0×`) with preserved pitch.
  - Clean plain-text double-click inline editing that preserves existing word timings.
- **Broadcast-Ready KTV Styling:**
  - Soft-edged gradient sweep, leading-edge glow, and beat sparkles.
  - Single-line, alternating two-line, and stacked layouts.
  - Intro/interlude countdown dots (`● ● ● ●`), duet vocal role colors (`[Male]` / `[Female]` / `[All]`), Mandarin Pinyin, Taiwan Zhuyin (horizontal & vertical), Cantonese Jyutping, and bilingual translation subtitles.
  - Reusable `.kstyle` presets and customizable studio themes.
- **Guided Render & Export:**
  - **Burn-in Video (`.mp4` / `.mov`):** Full KTV music video export with optional dual-track audio (Original Vocals + Instrumental).
  - **Alpha Channel Video:** Transparent-background overlays in `ProRes 4444`, `HEVC Alpha`, `VP9 Alpha`, and `QuickTime RLE`.
  - **Subtitles:** `.ASS`, `.SRT`, `.LRC`, and word-timed `.ELRC`.
  - Portable `.kproj` projects and `.kpack` media archive packaging.

### Download & Verification (Windows x64)

| File | Size | SHA-256 |
| :--- | :--- | :--- |
| `LyricPulse_v0.1.0_windows_x64_setup.exe` | 504.8 MB (529,322,443 bytes) | `012e725de6f17060ed70e21d68d20754994c9a374c80bbde8deadfc236faf709` |

Verify on Windows PowerShell:
```powershell
Get-FileHash .\LyricPulse_v0.1.0_windows_x64_setup.exe -Algorithm SHA256
```

### Important Notes & Licensing

- **AI Models Not Bundled:** This installer does **not** contain third-party AI model weights. If you choose to use AI vocal separation, forced alignment, or transcription, download only the models you need inside **Settings → AI Models & Engine**. Once downloaded, all processing runs locally offline.
- **License:** LyricPulse source code is licensed under **GNU GPL-3.0**. Corresponding Source for this release is available via the `v0.1.0` tag in the repository. Bundled runtime components (including FFmpeg/FFprobe under GPL-3.0, PySide6 under LGPL-3.0/GPL-3.0, and Noto Sans CJK under OFL-1.1) and external AI model license notices (including non-commercial `CC-BY-NC-4.0` alignment models) are documented in `THIRD_PARTY_LICENSES.md`.

---


欢迎使用 **LyricPulse v0.1.0** —— 专为 KTV 与歌词视频创作者打造的桌面端卡拉 OK 字幕工作站首个公开版本。

### 核心亮点

- **专业非线性编辑（NLE）工作区**：采用低饱和深色专业界面，整合媒体区、歌词编辑器、实时视频预览（下方支持一键开关广播安全框参考线）、折叠式字幕样式检视器与多轨时间轴。
- **多轨卡拉字幕（最多支持 5 轨）**：支持导入多份字幕文件或直接粘贴歌词新建字幕轨，轻松应对同一视频制作普通话、粤语、仅注音、双语等多版本卡拉需求；完成单轨校对后，可将精准逐字时间一键同步应用到其他字幕轨。
- **本地 AI 智能歌词同步**：
  - 内置本地人声分离，提取纯净干声提升对拍精度，并同步获得伴奏音轨。
  - 零改字强制对齐，100% 保留原始歌词与标点，精准匹配歌手演唱位置。
  - 支持普通话、粤语、英语、马来语及多语种混唱的语音转写歌词。
  - 支持自然拖音延展，并提供按句分组的待校对队列，句内高亮低置信度字词，支持点击试听、单句重对齐与一键标记已校对。
- **顺手的手动打点与精修**：
  - 时间轴支持切换干声波形与频谱图。
  - 磁性连音边界拖拽（按 `Alt` 单独微调单字，按 `Shift` 平移整句）。
  - 支持 `0.5×` / `0.75×` / `1.0×` 变速不变调慢放敲击打点（Tap-to-Sync）。
  - 双击即可直接以纯文本编辑歌词，自动保留原有逐字时间轴。
- **广播级 KTV 视觉样式**：
  - 软边缘羽化扫光、扫字前沿光晕与节拍星光特效。
  - 支持单行、双行交替、双行叠排布局。
  - 支持前奏 / 间奏倒数指示灯（`● ● ● ●`）、男女对唱分色角色（`[男]` / `[女]` / `[合]`）、汉语拼音、台湾注音（横排 / 竖排）、粤语拼音及双语译文显示。
  - 支持 `.kstyle` 样式预设管理与多套界面主题切换。
- **引导式渲染与多格式导出**：
  - **成片烧录（`.mp4` / `.mov`）**：支持一键合成成品 KTV MV，可选双音轨（原唱 + 伴奏自由切换）。
  - **透明通道视频（Alpha）**：支持 `ProRes 4444`、`HEVC Alpha`、`VP9 Alpha`、`QuickTime RLE`，方便直接导入主流剪辑软件合成。
  - **纯字幕文件**：支持导出 `.ASS`、`.SRT`、`.LRC` 与逐字 `.ELRC`。
  - 支持 `.kproj` 工程保存与 `.kpack` 工程媒体一键打包。

### 下载与校验（Windows x64）

| 文件名 | 文件大小 | SHA-256 校验值 |
| :--- | :--- | :--- |
| `LyricPulse_v0.1.0_windows_x64_setup.exe` | 504.8 MB（529,322,443 字节） | `012e725de6f17060ed70e21d68d20754994c9a374c80bbde8deadfc236faf709` |

在 Windows PowerShell 中校验文件完整性：
```powershell
Get-FileHash .\LyricPulse_v0.1.0_windows_x64_setup.exe -Algorithm SHA256
```

### 使用须知与开源协议

- **AI 模型未随安装包捆绑**：本安装包**不包含**任何第三方 AI 模型权重。如需使用 AI 人声分离、强制对齐或语音转写功能，请在软件内 **设定 → AI 模型与引擎** 中按需下载所需模型；下载完成后即可全程本地离线运行。
- **开源许可与版权边界**：LyricPulse 源代码采用 **GNU GPL-3.0** 协议开源，本版本对应源码可在仓库 `v0.1.0` 标签获取。随附运行库（含 GPL-3.0 的 FFmpeg/FFprobe、LGPL-3.0/GPL-3.0 的 PySide6、OFL-1.1 的 Noto Sans CJK 字体等）及用户自行下载的外部 AI 模型协议说明（含部分非商业 `CC-BY-NC-4.0` 对齐模型）请详见 `THIRD_PARTY_LICENSES.md`。
