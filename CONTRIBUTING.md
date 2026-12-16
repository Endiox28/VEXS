# Contributing to VEXS (Video Engine & eXchange Studio)

Thank you for your interest in contributing to **VEXS**! Because VEXS handles real-time video/audio streams and low-level GPU pipelines, every pull request must adhere strictly to the project's safety and performance rules.

---

## Mandatory Engineering Standards

1. **Zero `unsafe` code (`unsafe_code = "forbid"`):**
   - Configured globally in the root [Cargo.toml](Cargo.toml). PRs introducing `unsafe` blocks or relaxing lints will be rejected.

2. **Zero `unwrap()`, `expect()`, or `panic!()` in production & tests:**
   - Workspace Clippy denies `unwrap_used`, `expect_used`, `panic`, `todo`, and `unimplemented`.
   - Use **`thiserror`** in library crates (`vexs-core`, `vexs-platform`, `vexs-compositor`, `vexs-audio`, `vexs-encoder`) to define explicit error enums.
   - Use **`anyhow`** only in the final binary (`vexs-ui`).

3. **Strict OS Platform Isolation:**
   - All OS-specific crates (`ashpd`, `pipewire`, `nokhwa`, `gtk`, and future Windows/macOS backends) must live exclusively inside `crates/vexs-platform` behind the `VideoCaptureSource`, `AudioCaptureSource`, and `SystemTrayHandle` traits.

4. **Real-Time Audio Determinism:**
   - Never allocate memory (`Vec`, `String`, `Box`), lock a `Mutex`, or perform I/O inside `vexs-audio`'s real-time mixer loop or audio capture callbacks. Use `ringbuf` lock-free SPSC rings and `std::sync::atomic` types.

5. **Zero-Copy GPU Video Paths:**
   - Keep source frames on the GPU (`wgpu::Texture`) once uploaded, and reuse non-blocking staging buffers (`AsyncFrameReadback`) when extracting frames for FFmpeg encoding.

6. **Documentation & Tests:**
   - Document all public types, traits, methods, and struct fields (`missing_docs = "warn"`).
   - Add unit or integration tests covering serialization, math, DSP, or container behavior (without using `.unwrap()` / `.expect()`).

---

## Verification Checklist Before Opening a PR

Run these three commands locally and ensure they exit with status `0`:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

---

## Pull Request Workflow

1. Fork the repository at <https://github.com/Endiox28/VEXS> and create a topic branch from `main`.
2. Keep changes incremental, focused, and free of placeholder `TODO` stubs.
3. Verify the full checklist above passes cleanly.
4. Open a pull request describing the motivation, architectural impact, and test coverage.
