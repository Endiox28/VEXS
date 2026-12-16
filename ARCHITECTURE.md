# VEXS (Video Engine & eXchange Studio) Architecture

VEXS is structured as a modular **Cargo Workspace** engineered around two foundational invariants:

1. **Zero `unsafe` code** (`unsafe_code = "forbid"` workspace-wide) and **no panicking error paths** (`unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`).
2. **Strict OS isolation & real-time determinism** across threads.

---

## Workspace Crates

| Crate | Responsibility | Key Dependencies |
| :--- | :--- | :--- |
| **`vexs-core`** | Pure OS-agnostic domain model: `StudioProject`, `Scene`, `SceneItem`, `Transform2D`, `VideoFilter`, `TransitionConfig` (`TransitionEasing` + shader params), `MacroSequence`, `AudioConfig`, `CommandHistory` (50-state Undo/Redo), cycle detection for nested scenes, chapter markers, and TOML serialization (`~/.config/vexs/session.toml`). | `serde`, `toml`, `thiserror`, `uuid`, `dirs` |
| **`vexs-platform`** | **Exclusive home for all OS-specific code.**<br/>• **Linux (`cfg(target_os = "linux")`):** `LinuxScreenCapture` (XDG Desktop Portal `ashpd` + `pipewire`), `NokhwaWebcamCapture` (`input-v4l`), `LinuxAudioCapture` (PipeWire PCM `f32`), `LinuxSystemTray` (`tray-icon` + GTK).<br/>• **Windows (`cfg(target_os = "windows")`):** `WindowsScreenCapture` (**Windows Graphics Capture** via `windows-capture`), `NokhwaWebcamCapture` (`input-msmf`), `WindowsAudioCapture` (WASAPI input + loopback via `cpal`), `WindowsSystemTray` (`tray-icon` on Win32 loop). | `ashpd`, `pipewire`, `gtk` (Linux) / `windows-capture`, `cpal` (Windows) / `nokhwa`, `tray-icon`, `ringbuf`, `thiserror` |
| **`vexs-compositor`** | Real-time `wgpu` rendering engine & WGSL shaders (`shader.wgsl`, `transition.wgsl`, `custom_filter.wgsl`, `yuv.wgsl`). Composites images, solid colors, frames, dynamic text, live video feeds, nested scenes, ping-pong custom/built-in **Source & Scene filter chains**, `Cut`/`Fade`/`Slide`/`Wipe`/`ZoomRotate`/`LumaMatte` + hot-reloadable `.wgsl` transitions validated via `wgpu::ErrorScope`, and **Multiview** thumbnails; runs GPU compute `RGBA8 → NV12 / YUV420P` packing and a rotating multi-slot `MAP_READ` ring-buffer. | `wgpu`, `bytemuck`, `ab_glyph`, `image`, `pollster`, `thiserror` |
| **`vexs-audio`** | Lock-free 48 kHz stereo real-time mixing thread reading each track's `ringbuf` producer without heap allocations or mutex locks. Runs per-track DSP: Gain (dB), Mute, `nnnoiseless` (RNNoise), Noise Gate, Compressor, Sidechain Ducking, Soft Limiter, and atomic Peak/RMS telemetry (`AtomicU32`). | `ringbuf`, `nnnoiseless`, `thiserror` |
| **`vexs-encoder`** | Synchronized FFmpeg pipeline (`ffmpeg-next`). Probes `h264_nvenc` / `hevc_nvenc` / `h264_mf` (Windows Media Foundation) / `h264_vaapi` (Linux) with clean fallback to `libx264` + AAC, drives concurrent local file recording (`.mkv`/`.mp4` with chapter markers), keyframe-pruned RAM Replay Buffer, RTMP/RTMPS/SRT streaming from a single encode pass, and lossless container trimming (`trim_media_lossless`). | `ffmpeg-next`, `ringbuf`, `thiserror` |
| **`vexs-ui`** | Final `eframe`/`egui` (`wgpu`) native binary (`vexs`) wiring user panels, a dedicated high-precision `"vexs-render-clock"` thread decoupled from UI/window events, real-time frame-budget telemetry, canvas manipulation, Simple/Advanced modes, Multiview grid, hotkeys (`global-hotkey`), embedded logo decoding, and local WebSocket control server (`127.0.0.1:4455`). | `eframe`, `egui`, `egui-wgpu`, `tokio-tungstenite`, `global-hotkey`, `anyhow` |

---

## Platform Isolation Rule

Only `vexs-platform` may depend on OS-specific crates (`ashpd`, `pipewire`, `gtk` on Linux; `windows-capture`, `cpal` on Windows; `nokhwa` / `tray-icon` gated per OS target). Every higher-level crate interacts strictly through generic abstractions:

- **`VideoCaptureSource`**: Exposes lifecycle/state and publishes decoded or captured frames via a lock-free `LatestFrameMailbox`, preventing UI or compositor stalls (`list_screen_capture_targets()` & `list_webcams()` provide OS-independent enumeration).
- **`AudioCaptureSource`**: Connects hardware/application/loopback audio streams to a `ringbuf` SPSC producer pushing `48 kHz` stereo interleaved `f32` PCM samples.
- **`SystemTrayHandle`**: Abstracts desktop tray menu events (`ToggleVisibility`, `SaveReplay`, `Quit`).

Supporting macOS in the future requires adding backend modules inside `vexs-platform` without modifying `vexs-core`, `vexs-compositor`, `vexs-audio`, or `vexs-encoder`.

---

## Real-Time Multi-Thread Pipeline

```text
  [Capture Threads: PipeWire / V4L2 / FFmpeg Media]
         │ (Pooled LatestFrameMailbox, 0 memset/alloc)   │
         ▼                                               ▼ (ringbuf SPSC, zero-alloc)
  [Dedicated "vexs-render-clock" Thread]          [vexs-audio Mixer Thread]
    ├─ Texture uploads (queue.write_texture)        ├─ Per-track DSP (RNNoise, Gate, Comp, Ducking)
    ├─ Scene & Filter WGSL passes                   ├─ Atomic Peak/RMS meters ──▶ UI Vu-meters
    ├─ GPU Compute Pass: RGBA8 → NV12 / YUV420P     └─ Master Mix (ringbuf SPSC)
    └─ Rotating 3-Slot MAP_READ Ring ────────────────────────┬───────────────┘
          ▲ (Recycled CPU buffers)                           ▼
          └────────────────────────────────────── [vexs-encoder Thread]
                                                    ├─ Shared H.264 + AAC Encode (zero swscale)
                                                    ├─▶ Disk Recording (.mkv/.mp4 + Chapters)
                                                    ├─▶ RAM Replay Buffer (Keyframe Ring)
                                                    └─▶ RTMP / RTMPS / SRT Live Stream

  [eframe / egui UI Thread]
    ├─ Reads latest off-screen GPU textures (zero-copy)
    ├─ Publishes immutable scene snapshots to render clock
    └─ Displays live FPS, GPU/CPU frame ms vs 16.6 ms budget, & drops
```

### Real-Time Non-Blocking Guarantees

1. **Decoupled Render Pacing:** `"vexs-render-clock"` drives capture ingestion, `wgpu` rendering, and rotating staging-buffer readback using hybrid sleep + sub-ms spin/yield pacing, completely insulated from `eframe`/`winit` UI stalls (window resizing, mouse drags, menus, or native file dialogs).
2. **Rotating GPU Readback & YUV Compute Conversion:** `yuv.wgsl` converts `Rgba8Unorm` directly to `NV12` (NVENC/VA-API) or `YUV420P` (x264) on the GPU, shrinking PCIe readback bandwidth by **2.66×** (3.11 MB vs 8.29 MB at 1080p) and eliminating per-frame CPU `swscale` + heap allocations via buffer recycling between `vexs-encoder` and `AsyncFrameReadback`.
3. **Real-Time Audio Determinism:** Inside `vexs-audio`'s mixer callback/loop, zero heap allocations (`Vec`, `String`, `Box`), zero blocking locks (`Mutex` / `RwLock`), and zero I/O syscalls ever occur.
4. **Safe Hot-Reload Shaders & Non-Blocking Macros:** Custom `.wgsl` transitions and filters are throttled-checked on disk every `250 ms` and compiled inside `wgpu::Device::push_error_scope(ErrorFilter::Validation)`, falling back seamlessly to `Fade`/passthrough on syntax errors while reporting diagnostics to the UI. `MacroSequence` timers (`DelayMs`) execute via `Instant` wakeups on the UI loop without sleeping any thread.
