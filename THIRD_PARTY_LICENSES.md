# Third-Party Licenses & Legal Boundaries

LyricPulse strictly separates licensing and legal responsibilities across **three distinct layers**:

1. **Layer 1 — LyricPulse Source Code** (GNU GPL-3.0)
2. **Layer 2 — Bundled Runtime Libraries, Binaries & Fonts** (included in release installers)
3. **Layer 3 — External AI Model Weights** (never bundled; downloaded separately by users on demand)

---

## Layer 1: LyricPulse Source Code

- **Copyright:** © 2026 LyricPulse Contributors (`jjsiew2014-art`)
- **License:** GNU General Public License v3.0 (`GPL-3.0-only`), see [`LICENSE`](./LICENSE).
- **Scope:** All Python source code under `app/` and `ai_worker/`, all Rust workspace crates under `crates/` (`karaoke-core`, `karaoke-audio`, `karaoke-exporter`, `karaoke-pybridge`), packaging scripts under `packaging/` and `scripts/`, and test suites under `tests/`.

### Corresponding Source Obligation (Binary Distributions)

When distributing compiled installers (such as Windows `.exe` or macOS `.dmg` packages on GitHub Releases), the Corresponding Source for that exact release tag is provided on the same GitHub Release page (via the tagged Git repository and GitHub source archives), in accordance with **GPL-3.0 Section 6**. For bundled GPL-3.0 FFmpeg binaries, upstream source information is listed in Layer 2 below.

### Dependency Compatibility Audit (No GPL-2.0-only Runtime Dependencies)

All runtime Python packages, Rust crates, and bundled binaries included in LyricPulse v0.1.0 have been audited for GPL-3.0 compatibility:

- **Zero `GPL-2.0-only` runtime dependencies** are linked or bundled.
- `PySide6` / `shiboken6` are dual/tri-licensed under `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` and are used under GPL-3.0-compatible terms.
- `FFmpeg` / `FFprobe` are built with `--enable-gpl --enable-version3` (GPL-3.0).
- `PyInstaller` is a build-time packaging tool licensed under GPL-2.0-or-later with an explicit bootloader exception permitting distribution of frozen applications under their own license.

### Contributions & Future Dual-Licensing Governance

LyricPulse currently accepts community contributions under the standard **inbound = outbound (GPL-3.0)** model.

- Contributors retain copyright over their contributions and license them to the project under **GPL-3.0**.
- Because there is no Contributor License Agreement (CLA) or copyright assignment in place, the project **cannot unilaterally relicense** contributor code under a proprietary or commercial dual license without obtaining explicit permission from every affected copyright holder.
- If the maintainers ever plan to offer a commercial dual-license in the future, a CLA must be established prior to accepting external pull requests intended for dual-licensed releases.

---

## Layer 2: Bundled Runtime Libraries, Binaries & Assets

The following third-party software and assets are bundled with official LyricPulse release packages:

### 1. Media Processing Binaries

| Component | Version / Build | License | Source / Upstream |
| :--- | :--- | :--- | :--- |
| **FFmpeg & FFprobe** | `9.0.1-full_build` (`--enable-gpl --enable-version3`, gyan.dev) | **GNU GPL-3.0** (`packaging/licenses/FFmpeg-LICENSE.txt`) | [ffmpeg.org](https://ffmpeg.org/download.html) · [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) |

> **FFmpeg Source Correspondence:** FFmpeg is invoked as an unmodified external executable. Full upstream FFmpeg source code and build configuration scripts are available from [ffmpeg.org/download.html](https://ffmpeg.org/download.html) and [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/).

### 2. Bundled Fonts

| Font Family | Files | License | Upstream |
| :--- | :--- | :--- | :--- |
| **Noto Sans CJK TC** | `NotoSansCJKtc-Regular.otf`, `NotoSansCJKtc-Bold.otf` | **SIL Open Font License 1.1 (OFL-1.1)** (`packaging/licenses/OFL.txt`) | [notofonts/noto-cjk](https://github.com/notofonts/noto-cjk) |

### 3. Python Runtime Libraries

| Package | License | Role |
| :--- | :--- | :--- |
| `PySide6`, `PySide6_Essentials`, `PySide6_Addons`, `shiboken6` | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | Desktop GUI & multimedia framework (Qt for Python) |
| `numpy` | BSD-3-Clause (with 0BSD / MIT / Zlib / CC0-1.0 components) | Numerical & audio array processing |
| `scipy` | BSD-3-Clause | Signal processing |
| `soundfile` | BSD-3-Clause | Audio file I/O (`libsndfile`, LGPL-2.1+) |
| `av` (PyAV) | BSD-3-Clause | Pythonic FFmpeg bindings |
| `pypinyin` | MIT | Mandarin Pinyin & Zhuyin conversion |
| `pycantonese` | MIT | Cantonese Jyutping phonetic conversion |
| `rustling` | MIT | Cantonese/linguistic processing support |
| `onnxruntime` (CPU release) | MIT | Local ONNX neural inference runtime |
| `faster-whisper` | MIT | Whisper speech recognition wrapper |
| `ctranslate2` | MIT | Fast transformer inference engine |
| `huggingface_hub` | Apache-2.0 | On-demand external model downloader |
| `tokenizers` | Apache-2.0 | Text tokenization |
| `protobuf` | BSD-3-Clause | Model metadata serialization |
| `PyYAML` | MIT | Configuration parsing |
| `tqdm` | MPL-2.0 AND MIT | Progress reporting |
| `certifi` | MPL-2.0 | TLS root certificates |

> **Note on NVIDIA CUDA Wheels:** Development environments may install proprietary NVIDIA CUDA runtime wheels (`nvidia-*`) for local GPU testing. Official Windows x64 CPU release installers (`-Backend cpu`) **do not bundle** NVIDIA proprietary CUDA libraries.

### 4. Rust Workspace Dependencies

All crates compiled into `karaoke_pybridge` and `setup_launcher` use permissive open-source licenses compatible with GPL-3.0:

| Crate(s) | License |
| :--- | :--- |
| `pyo3`, `serde`, `serde_json`, `rustfft`, `thiserror`, `num-traits`, `num-complex`, `once_cell`, `bitflags`, `ahash`, `hashbrown`, `smallvec`, `libc`, `syn`, `quote`, `proc-macro2` | `MIT OR Apache-2.0` |
| `rusqlite` / `libsqlite3-sys` (bundled SQLite: Public Domain) | `MIT` |
| `zerocopy`, `zerocopy-derive` | `BSD-2-Clause OR Apache-2.0 OR MIT` |
| `memchr` | `Unlicense OR MIT` |
| `target-lexicon` | `Apache-2.0 WITH LLVM-exception` |
| `unicode-ident` | `(MIT OR Apache-2.0) AND Unicode-3.0` |

---

## Layer 3: External AI Model Weights (Not Bundled — User-Downloaded)

**LyricPulse does NOT include, embed, or redistribute any AI model weights in this Git repository or in any binary installer.**

If you choose to enable AI features (Vocal Separation, Forced Alignment, or Speech-to-Lyrics Transcription), the in-app Model Manager downloads weights directly from third-party upstream repositories (such as Hugging Face or user-selected mirrors) into your local user cache directory. Each model remains governed solely by its own upstream license:

| Model | Purpose | Upstream License | Commercial Use Note |
| :--- | :--- | :--- | :--- |
| **Mel-Band RoFormer Kim Vocal (ONNX)** | Vocal / instrumental separation | **MIT** | Permitted under MIT |
| **Meta MMS-FA 300M INT8 (ONNX)** | Multi-language forced alignment | **CC-BY-NC-4.0** | **Non-Commercial only** — review upstream license before commercial use |
| **TuneStudio Singing Aligner (ONNX)** | Singing sustain & boundary refinement | **CC-BY-NC-4.0** | **Non-Commercial only** — review upstream license before commercial use |
| **FunASR SenseVoice-Small INT8 (ONNX)** | Mandarin / Cantonese / English speech recognition | **MIT** | Permitted under MIT |
| **Whisper Large-v3 Turbo CT2** | Malay / multilingual speech recognition | **MIT** | Permitted under MIT |

> **Important:** Because models such as `Meta MMS-FA 300M` and `TuneStudio Singing Aligner` are licensed under **CC-BY-NC-4.0 (Non-Commercial)**, they are legally incompatible with GPL-3.0 bundling and are therefore kept strictly isolated from LyricPulse's source code and installers. Users are responsible for complying with the license terms of any external model they choose to download or import.
