# MantisStudio Architecture

MantisStudio is structured as a modular **Cargo Workspace** engineered around two foundational invariants:

1. **Zero `unsafe` code** (`unsafe_code = "forbid"` workspace-wide) and **no panicking error paths** (`unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`).
2. **Strict OS isolation & real-time determinism** across threads.

---

## Workspace Crates

| Crate | Responsibility | Key Dependencies |
| :--- | :--- | :--- |
| **`mantis-core`** | Pure OS-agnostic domain model: `StudioProject`, `Scene`, `SceneItem`, `Transform2D`, `VideoFilter`, `AudioConfig`, `CommandHistory` (50-state Undo/Redo), cycle detection for nested scenes, chapter markers, and TOML serialization (`~/.config/mantis-studio/session.toml`). | `serde`, `toml`, `thiserror`, `uuid`, `dirs` |
| **`mantis-platform`** | **Exclusive home for all OS-specific code.** Implements `LinuxScreenCapture` (XDG Desktop Portal via `ashpd` + `pipewire`), `LinuxWebcamCapture` (`nokhwa` V4L2 MJPEG/YUYV), `LinuxAudioCapture` (PipeWire PCM `f32` streams), and `LinuxSystemTray` (`tray-icon` + GTK loop) behind platform-agnostic Rust traits. | `ashpd`, `pipewire`, `nokhwa`, `tray-icon`, `gtk`, `ringbuf`, `thiserror` |
| **`mantis-compositor`** | Real-time `wgpu` rendering engine & WGSL shaders. Composites images, solid colors, frames, dynamic text (`ab_glyph` + `epaint_default_fonts`), live video feeds, nested scenes, Chroma Key + color grading + rounded corner filters, Cut/Crossfade transitions, and **Multiview** scene thumbnails, plus non-blocking async GPU readback (`AsyncFrameReadback`). | `wgpu`, `bytemuck`, `ab_glyph`, `image`, `thiserror` |
| **`mantis-audio`** | Lock-free 48 kHz stereo real-time mixing thread reading each track's `ringbuf` producer without heap allocations or mutex locks. Runs per-track DSP: Gain (dB), Mute, `nnnoiseless` (RNNoise), Noise Gate, Compressor, Sidechain Ducking, Soft Limiter, and atomic Peak/RMS telemetry (`AtomicU32`). | `ringbuf`, `nnnoiseless`, `thiserror` |
| **`mantis-encoder`** | Synchronized FFmpeg pipeline (`ffmpeg-next`). Probes `h264_nvenc` / `h264_vaapi` with clean fallback to `libx264` + AAC, drives concurrent local file recording (`.mkv`/`.mp4` with chapter markers), keyframe-pruned RAM Replay Buffer, RTMP/RTMPS/SRT streaming from a single encode pass, and lossless container trimming (`trim_media_lossless`). | `ffmpeg-next`, `ringbuf`, `thiserror` |
| **`mantis-ui`** | Final `eframe`/`egui` (`wgpu`) native binary wiring user panels, canvas manipulation (snapping, `Alt`-crop, group dragging), Simple/Advanced modes, Multiview grid, global/fallback hotkeys (`global-hotkey`), embedded logo decoding, and local WebSocket JSON control server (`127.0.0.1:4455`). | `eframe`, `egui`, `egui-wgpu`, `tokio-tungstenite`, `global-hotkey`, `anyhow` |

---

## Platform Isolation Rule

Only `mantis-platform` may depend on OS-specific crates (`ashpd`, `pipewire`, `nokhwa`, `gtk`). Every higher-level crate interacts strictly through generic abstractions:

- **`VideoCaptureSource`**: Exposes lifecycle/state and publishes decoded or captured frames via a lock-free `LatestFrameMailbox`, preventing UI or compositor stalls.
- **`AudioCaptureSource`**: Connects hardware/application audio streams to a `ringbuf` SPSC producer pushing `48 kHz` stereo interleaved `f32` PCM samples.
- **`SystemTrayHandle`**: Abstracts desktop tray menu events (`ToggleVisibility`, `SaveReplay`, `Quit`).

Supporting macOS or Windows in the future requires adding backend modules inside `mantis-platform` without modifying `mantis-core`, `mantis-compositor`, `mantis-audio`, or `mantis-encoder`.

---

## Real-Time Multi-Thread Pipeline

```text
  [Capture Threads: PipeWire / V4L2 / FFmpeg Media]
         │                               │
         ▼ (LatestFrameMailbox)          ▼ (ringbuf SPSC, zero-alloc)
  [UI + wgpu Render Thread]       [mantis-audio Mixer Thread]
    ├─ Texture uploads              ├─ Per-track DSP (RNNoise, Gate, Comp, Ducking)
    ├─ Scene & Filter WGSL passes   ├─ Atomic Peak/RMS meters ──▶ UI Vu-meters
    ├─ Cut / Crossfade & Multiview  └─ Master Mix (ringbuf SPSC)
    └─ AsyncFrameReadback ───────────────────────┬───────────────┘
                                                 ▼
                                    [mantis-encoder Thread]
                                      ├─ Shared H.264 + AAC Encode
                                      ├─▶ Disk Recording (.mkv/.mp4 + Chapters)
                                      ├─▶ RAM Replay Buffer (Keyframe Ring)
                                      └─▶ RTMP / RTMPS / SRT Live Stream
```

### Real-Time Audio Guarantee

Inside `mantis-audio`'s mixer callback/loop:

- **Zero heap allocations** (`Vec`, `String`, `Box` are never allocated per block).
- **Zero blocking locks** (`Mutex` / `RwLock` are forbidden in the mixing loop; parameter updates flow via `AtomicU32` / `AtomicBool`, and track topology changes arrive over lock-free `ringbuf` command rings).
- **No I/O or syscalls** inside DSP processing.
