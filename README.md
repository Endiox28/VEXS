<p align="center">
  <img src="assets/logo.png?v=2" width="160" alt="VEXS Logo" />
</p>

<h1 align="center">VEXS — Video Engine & eXchange Studio</h1>

<p align="center">
  <strong>Modern, ultra-fast, 100% pure safe Rust alternative to OBS Studio.</strong><br/>
  Zero-copy GPU compositing, lock-free real-time audio DSP, and instant workflows out of the box.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust" alt="Rust Edition 2024" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/Linux-Wayland%20%2F%20X11-brightgreen?logo=linux" alt="Linux Wayland/X11" />
  <img src="https://img.shields.io/badge/Windows%2011-WGC%20%2F%20WASAPI-0078D6?logo=windows" alt="Windows 11" />
  <img src="https://img.shields.io/badge/unsafe__code-forbid-success" alt="Zero unsafe" />
</p>

---

## Why VEXS?

OBS Studio defined desktop broadcasting, but its C/C++ codebase carries legacy complexity, manual plugin hunting for everyday ergonomics, and heavy CPU/IPC overhead on modern Wayland desktops.

**VEXS (Video Engine & eXchange Studio)** is engineered from the ground up in **100% safe Rust** (`#![forbid(unsafe_code)]` workspace-wide) around a GPU-first `wgpu` pipeline, strict real-time lock-free audio mixing, and modern creator ergonomics built straight into the core application.

> 📖 **Documentation:** [Architecture Guide](ARCHITECTURE.md) · [Contributing Guidelines](CONTRIBUTING.md) · Licenses: [MIT](LICENSE-MIT) / [Apache-2.0](LICENSE-APACHE)

---

## Key Features

| Subsystem | Capabilities |
| :--- | :--- |
| **GPU Compositor (`wgpu` + WGSL)** | Zero-copy GPU scene graph, multi-pass nested scenes (with cycle detection), chainable **Source & Scene filter stacks** (GPU Chroma Key + spill suppression, Color Grading, Rounded Corners with Border & Drop Shadow, plus custom `.wgsl` filters), built-in GPU transitions (`Cut`, `Fade`, 4-dir `Slide`, `Wipe`, `ZoomRotate`, `LumaMatte`) with easing (`Linear`, `EaseInOut`, `CubicBezier`), hot-reloadable external `.wgsl` shaders with safe `wgpu` validation, real-time **Multiview** thumbnails, and **WGSL Compute `RGBA → NV12 / YUV420P`** conversion on GPU. |
| **Native Video Capture** | **Linux:** Wayland & X11 Screen/Window capture via XDG Desktop Portal (`ashpd`) & `pipewire` (`MemFd`/DMA-BUF, pooled `LatestFrameMailbox`) + V4L2 MJPEG webcams (`nokhwa`).<br/>**Windows 11:** Monitor/Window capture via **Windows Graphics Capture** (`windows-capture`) + **Media Foundation** (`input-msmf`) webcams. |
| **Lock-Free Real-Time Audio DSP** | **Linux:** PipeWire mic, system monitor & per-app capture.<br/>**Windows 11:** WASAPI microphone & desktop loopback via `cpal` (lock-free `ringbuf` push, zero heap allocations/mutexes).<br/>DSP: `nnnoiseless` (RNNoise), Noise Gate, Compressor, Soft Limiter, Sidechain Ducking, Peak/RMS meters. |
| **Hardware FFmpeg Encoding** | Auto-probed **NVENC** (`h264_nvenc` / `hevc_nvenc`), **Media Foundation** (`h264_mf` on Windows), and **VA-API** (`h264_vaapi` on Linux) with `libx264` fallback + AAC encoding fed from a rotating 3-slot non-blocking `wgpu::Buffer` readback ring (`AsyncFrameReadback`). |
| **Decoupled Render Clock & Telemetry** | Dedicated high-precision `"vexs-render-clock"` thread insulated from `eframe`/`winit` UI events (mouse movement, window resize, menus, dialogs), with live status bar metrics: **Compositor FPS**, **Frame Time (ms)** vs target frame budget (`16.6 ms` @ 60 FPS alert), and **Dropped Frames**. |
| **Replay Buffer & Live Streaming** | Keyframe-aligned circular RAM Replay Buffer (15 s – 5 min) + concurrent **RTMP / RTMPS** (`flv`) & **SRT** (`mpegts`) live streaming sharing a single encode pass. |
| **Creator Ergonomics & Macros** | Progressive **"Easy to play, hard to master"** UI (**Simple** quick sliders & transitions vs **Advanced** Studio Mode, filter stacks, shaders, and settings), **Scene Macros & Automations** (`OnSceneEnter`, `OnSceneLeave`, keyboard shortcuts, non-blocking timed sequences), global **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`, 50 snapshots), collapsible source folders, MKV/MP4 chapter markers (`Ctrl+M`), instant **Lossless Trim**, magnetic canvas guides, `Alt`-drag crop handles, `~/.config/vexs/session.toml` autosave, system tray (`tray-icon`), and local WebSocket API (`127.0.0.1:4455`). |

---

## System Prerequisites

VEXS links dynamically against PipeWire, FFmpeg, GTK3 (system tray), and V4L2/X11 development libraries on Linux.

### Debian / Ubuntu

```bash
sudo apt update
sudo apt install -y \
  build-essential pkg-config clang libclang-dev \
  libpipewire-0.3-dev \
  libavcodec-dev libavformat-dev libavutil-dev libavfilter-dev libavdevice-dev libswscale-dev libswresample-dev \
  libgtk-3-dev libxdo-dev libv4l-dev libudev-dev
```

### Arch Linux / Garuda Linux

```bash
sudo pacman -S --needed \
  base-devel pkgconf clang \
  pipewire ffmpeg \
  gtk3 xdotool v4l-utils
```

### Fedora

```bash
sudo dnf install -y \
  gcc gcc-c++ pkgconf-pkg-config clang-devel \
  pipewire-devel \
  ffmpeg-free-devel \
  gtk3-devel libxdo-devel libv4l-devel systemd-devel
```

*(Note: on Fedora, enable RPM Fusion `ffmpeg-devel` if full non-free H.264/AAC codec support is desired.)*

### Windows 11 (MSVC)

1. Install **Visual Studio Build Tools 2022** (*Desktop development with C++* + Windows 11 SDK) and **LLVM / Clang** (`winget install LLVM.LLVM` or `choco install llvm`).
2. Extract a shared FFmpeg 7.x build (e.g. `ffmpeg-n7.1-latest-win64-gpl-shared-7.1.zip` from BtbN/FFmpeg-Builds) to `C:\ffmpeg` and set:

```powershell
$env:FFMPEG_DIR = "C:\ffmpeg"
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
$env:Path += ";C:\ffmpeg\bin;C:\Program Files\LLVM\bin"
```

Default paths on Windows:
- **Session & Shaders:** `%APPDATA%\vexs\session.toml` and `%APPDATA%\vexs\transitions\`
- **Recordings & Replays:** `%USERPROFILE%\Videos\VEXS\`

---

## Building & Running

Requires **Rust 1.95+** (Edition 2024).

```bash
# Clone the repository
git clone https://github.com/Endiox28/VEXS.git
cd VEXS

# Run the full test suite and strict linter
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build and launch the studio binary (`vexs`) in release mode
cargo build --release -p vexs-ui
cargo run --release -p vexs-ui --bin vexs
```

### Portable Packaging (Windows 11)

To produce a standalone `dist\VEXS-win64\` folder containing `vexs.exe`, FFmpeg DLLs, logo, and documentation:

```powershell
.\packaging\windows\package-windows.ps1
```

### Local Desktop Installation (Linux)

To install the `vexs` binary, icon, and application launcher into `~/.local`:

```bash
./packaging/linux/install-local.sh
```

---

## Workspace Structure

```text
VEXS/
├── assets/logo.png?v=2                 # Official embedded application icon
├── crates/
│   ├── vexs-core/                  # Data model (Scenes, Sources, History, TOML config)
│   ├── vexs-platform/              # OS-isolated capture & tray traits (Linux PipeWire/V4L2/Portal)
│   ├── vexs-compositor/            # Real-time wgpu GPU compositor & WGSL shader pipeline
│   ├── vexs-audio/                 # Lock-free real-time mixer & DSP (RNNoise, Gate, Compressor, Ducking)
│   ├── vexs-encoder/               # FFmpeg muxer, NVENC/VA-API/x264, Replay Buffer, RTMP/SRT, Trim
│   └── vexs-ui/                    # Native eframe/egui application (`vexs`) & WebSocket API
└── packaging/linux/                # vexs.desktop entry & local install script
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for threading guarantees and data flow diagrams.

---

## Custom WGSL Shaders (Transitions & Filters)

Advanced creators can drop custom `.wgsl` transition shaders into `~/.config/vexs/transitions/` (hot-reloaded automatically on save; invalid shaders never panic and fall back safely to `Fade` while displaying diagnostics inline).

VEXS automatically provides the vertex shader (`vs_fullscreen`), `VertexOutput` (`uv: vec2<f32>`), textures (`tex_outgoing`, `tex_incoming`, `blend_sampler`, `tex_luma_mask`), and `params: TransitionUniforms` (`progress`, `intensity`, `angle_rad`, `softness`, `time_sec`, `color`). Save this example as `~/.config/vexs/transitions/diagonal_glow.wgsl`:

```wgsl
@fragment
fn fs_transition(in: VertexOutput) -> @location(0) vec4<f32> {
    let a = textureSample(tex_outgoing, blend_sampler, in.uv);
    let b = textureSample(tex_incoming, blend_sampler, in.uv);
    let edge = dot(in.uv - vec2<f32>(0.5), vec2<f32>(cos(params.angle_rad), sin(params.angle_rad))) + 0.5;
    let wave = smoothstep(params.progress - 0.12, params.progress + 0.12, edge);
    let glow = exp(-abs(edge - params.progress) * 28.0) * params.intensity;
    return mix(b, a, wave) + params.color * glow;
}
```

Custom **Source / Scene filter shaders** expose `src_tex`, `src_sampler`, and `params: CustomFilterUniforms` (`intensity`, `angle_rad`, `time_sec`, `color`) with entry point `@fragment fn fs_filter(in: VertexOutput) -> @location(0) vec4<f32>`.

---

## License

VEXS is dual-licensed under either:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
