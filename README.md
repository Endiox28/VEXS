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
| **GPU Compositor (`wgpu` + WGSL)** | Zero-copy GPU scene graph, multi-pass nested scenes (with cycle detection), GPU Chroma Key (green/blue screen + spill suppression), color grading (brightness, contrast, saturation, gamma), rounded-corner webcam masks, live Crossfade & Cut transitions, real-time **Multiview** thumbnails, and **WGSL Compute `RGBA → NV12 / YUV420P`** conversion on GPU. |
| **Native Video Capture** | Wayland & X11 Screen/Window capture via XDG Desktop Portal (`ashpd`) & `pipewire` (`MemFd` / DMA-BUF diagnostics, zero-reallocation `LatestFrameMailbox` buffer pool) + high-FPS V4L2 MJPEG webcam capture (`nokhwa`) with YUYV fallback. |
| **Lock-Free Real-Time Audio DSP** | PipeWire microphone, desktop monitor, and per-application audio capture pushed over `ringbuf` (zero heap allocations or mutexes in audio paths), `nnnoiseless` neural denoising (RNNoise), Noise Gate, Dynamic Compressor, Soft Limiter, Sidechain Ducking, and atomic Peak/RMS meters. |
| **Hardware FFmpeg Encoding** | Auto-probed **NVENC** (`h264_nvenc`) & **VA-API** (`h264_vaapi`) with `libx264` fallback + AAC encoding fed from a rotating 3-slot non-blocking `wgpu::Buffer` readback ring (`AsyncFrameReadback`) with encoder buffer recycling. |
| **Decoupled Render Clock & Telemetry** | Dedicated high-precision `"vexs-render-clock"` thread insulated from `eframe`/`winit` UI events (mouse movement, window resize, menus, dialogs), with live status bar metrics: **Compositor FPS**, **Frame Time (ms)** vs target frame budget (`16.6 ms` @ 60 FPS alert), and **Dropped Frames**. |
| **Replay Buffer & Live Streaming** | Keyframe-aligned circular RAM Replay Buffer (15 s – 5 min) + concurrent **RTMP / RTMPS** (`flv`) & **SRT** (`mpegts`) live streaming sharing a single encode pass. |
| **Creator Ergonomics (Anti-OBS)** | Global **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`, 50 snapshots), **Simple / Advanced** UI mode switch, **Studio Mode** (Preview/Program), collapsible source folders/groups, MKV/MP4 chapter markers (`Ctrl+M`), instant **Lossless Trim** (*remux* with Start/End sliders), magnetic canvas guides, `Alt`-drag crop handles, auto-saved `~/.config/vexs/session.toml`, system tray (`tray-icon`), and local WebSocket control API (`127.0.0.1:4455`). |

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

## License

VEXS is dual-licensed under either:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
