<p align="center">
  <img src="assets/logo.png" width="160" alt="RBS Logo" />
</p>

<h1 align="center">RBS — Rust Broadcaster Software</h1>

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

## Why RBS?

OBS Studio defined desktop broadcasting, but its C/C++ codebase carries legacy complexity, manual plugin hunting for everyday ergonomics, and heavy CPU/IPC overhead on modern Wayland desktops.

**RBS (Rust Broadcaster Software)** is engineered from the ground up in **100% safe Rust** (`#![forbid(unsafe_code)]` workspace-wide) around a GPU-first `wgpu` pipeline, strict real-time lock-free audio mixing, and modern creator ergonomics built straight into the core application.

> 📖 **Documentation:** [Architecture Guide](ARCHITECTURE.md) · [Contributing Guidelines](CONTRIBUTING.md) · Licenses: [MIT](LICENSE-MIT) / [Apache-2.0](LICENSE-APACHE)

---

## Key Features

| Subsystem | Capabilities |
| :--- | :--- |
| **GPU Compositor (`wgpu` + WGSL)** | Zero-copy GPU scene graph, multi-pass nested scenes (with cycle detection), GPU Chroma Key (green/blue screen + spill suppression), color grading (brightness, contrast, saturation, gamma), rounded-corner webcam masks, live Crossfade & Cut transitions, and real-time **Multiview** thumbnails. |
| **Native Video Capture** | Wayland & X11 Screen/Window capture via XDG Desktop Portal (`ashpd`) & `pipewire` with `restore_token` persistence, plus high-FPS V4L2 MJPEG webcam capture (`nokhwa`) with YUYV fallback. |
| **Lock-Free Real-Time Audio DSP** | PipeWire microphone, desktop monitor, and per-application audio capture pushed over `ringbuf` (zero heap allocations or mutexes in audio paths), `nnnoiseless` neural denoising (RNNoise), Noise Gate, Dynamic Compressor, Soft Limiter, Sidechain Ducking, and atomic Peak/RMS meters. |
| **Hardware FFmpeg Encoding** | Auto-probed **NVENC** (`h264_nvenc`) & **VA-API** (`h264_vaapi`) with `libx264` fallback + AAC encoding using non-blocking async GPU frame readback (`wgpu::Buffer`). |
| **Replay Buffer & Live Streaming** | Keyframe-aligned circular RAM Replay Buffer (15 s – 5 min) + concurrent **RTMP / RTMPS** (`flv`) & **SRT** (`mpegts`) live streaming sharing a single encode pass. |
| **Creator Ergonomics (Anti-OBS)** | Global **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`, 50 snapshots), **Simple / Advanced** UI mode switch, **Studio Mode** (Preview/Program), collapsible source folders/groups, MKV/MP4 chapter markers (`Ctrl+M`), instant **Lossless Trim** (*remux* with Start/End sliders), magnetic canvas guides, `Alt`-drag crop handles, auto-saved `~/.config/rbs/session.toml`, system tray (`tray-icon`), and local WebSocket control API (`127.0.0.1:4455`). |

---

## System Prerequisites

RBS links dynamically against PipeWire, FFmpeg, GTK3 (system tray), and V4L2/X11 development libraries on Linux.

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
git clone https://github.com/Endiox28/RBS.git
cd RBS

# Run the full test suite and strict linter
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build and launch the studio binary (`rbs`) in release mode
cargo build --release -p rbs-ui
cargo run --release -p rbs-ui --bin rbs
```

### Local Desktop Installation (Linux)

To install the `rbs` binary, icon, and application launcher into `~/.local`:

```bash
./packaging/linux/install-local.sh
```

---

## Workspace Structure

```text
RBS/
├── assets/logo.png                 # Official embedded application icon
├── crates/
│   ├── rbs-core/                   # Data model (Scenes, Sources, History, TOML config)
│   ├── rbs-platform/               # OS-isolated capture & tray traits (Linux PipeWire/V4L2/Portal)
│   ├── rbs-compositor/             # Real-time wgpu GPU compositor & WGSL shader pipeline
│   ├── rbs-audio/                  # Lock-free real-time mixer & DSP (RNNoise, Gate, Compressor, Ducking)
│   ├── rbs-encoder/                # FFmpeg muxer, NVENC/VA-API/x264, Replay Buffer, RTMP/SRT, Trim
│   └── rbs-ui/                     # Native eframe/egui application (`rbs`) & WebSocket API
└── packaging/linux/                # rbs.desktop entry & local install script
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for threading guarantees and data flow diagrams.

---

## License

RBS is dual-licensed under either:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
