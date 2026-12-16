//! High-precision decoupled render, GPU readback, and encoder feed clock thread.
//!
//! Runs GPU composition (`Compositor`), live video capture uploads (`CaptureManager` /
//! `MediaManager`), WGSL YUV conversion (`AsyncFrameReadback::new_with_gpu`), and
//! encoder submission (`OutputVideoSink`) on an independent thread timed to the canvas
//! framerate, completely insulated from `eframe`/`winit` UI stalls (mouse moves, window
//! resizing, context menus, or native file dialogs).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::egui;
use tracing::error;
use vexs_compositor::{AsyncFrameReadback, Compositor, ReadbackFrame, ReadbackPixelFormat};
use vexs_core::{CanvasConfig, Scene, SceneId, SceneItem, SourceId, SourceKind, TransitionConfig};
use vexs_encoder::{EncodedVideoFormat, EncodedVideoInput, OutputVideoSink};
use vexs_platform::RingAudioSource;

use crate::capture_manager::{CaptureManager, CaptureSnapshot};
use crate::media_manager::MediaManager;

/// Lightweight lookup table of natural `[width, height]` sizes published to UI panels and canvas.
#[derive(Debug, Clone, Default)]
pub struct SourceSizeLookup {
    sizes: HashMap<SourceId, [f32; 2]>,
    output_size: [u32; 2],
}

impl SourceSizeLookup {
    /// Returns the natural `[width, height]` of `item` for canvas bounding boxes and fitting.
    #[must_use]
    pub fn item_natural_size(&self, item: &SceneItem) -> [f32; 2] {
        if let Some(&sz) = self.sizes.get(&item.id) {
            return sz;
        }
        match &item.kind {
            SourceKind::Image { .. } | SourceKind::Text { .. } => [400.0, 120.0],
            SourceKind::Frame { size, .. } => [size[0] as f32, size[1] as f32],
            SourceKind::ScreenCapture { .. }
            | SourceKind::Webcam { .. }
            | SourceKind::MediaFile { .. } => [1280.0, 720.0],
            SourceKind::NestedScene { .. } => [
                self.output_size[0].max(1) as f32,
                self.output_size[1].max(1) as f32,
            ],
            SourceKind::Color { .. } => [400.0, 300.0],
            SourceKind::Group { .. } => [0.0, 0.0],
        }
    }
}

/// Lock-free real-time render and readback performance telemetry displayed in the status bar.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompositorTelemetry {
    /// Actual measured compositor rate in frames per second.
    pub measured_fps: f32,
    /// Smoothed CPU/GPU render + readback schedule time per frame in milliseconds.
    pub frame_time_ms: f32,
    /// Target frame budget in milliseconds (e.g. `16.67 ms` at 60 FPS).
    pub frame_budget_ms: f32,
    /// Total frames missed due to budget overrun or readback ring saturation.
    pub compositor_dropped_frames: u64,
    /// Readback frames skipped specifically due to staging ring back-pressure.
    pub readback_drops: u64,
    /// Number of staging `wgpu::Buffer` slots currently mapping in flight.
    pub in_flight_readback_slots: usize,
}

#[derive(Debug, Default)]
struct AtomicCompositorTelemetry {
    measured_fps_tenths: AtomicU32,
    frame_time_us: AtomicU32,
    frame_budget_us: AtomicU32,
    compositor_dropped_frames: AtomicU64,
    readback_drops: AtomicU64,
    in_flight_slots: AtomicU32,
}

impl AtomicCompositorTelemetry {
    fn snapshot(&self) -> CompositorTelemetry {
        CompositorTelemetry {
            measured_fps: self.measured_fps_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            frame_time_ms: self.frame_time_us.load(Ordering::Relaxed) as f32 / 1000.0,
            frame_budget_ms: self.frame_budget_us.load(Ordering::Relaxed) as f32 / 1000.0,
            compositor_dropped_frames: self.compositor_dropped_frames.load(Ordering::Relaxed),
            readback_drops: self.readback_drops.load(Ordering::Relaxed),
            in_flight_readback_slots: self.in_flight_slots.load(Ordering::Relaxed) as usize,
        }
    }
}

/// Latest project scene snapshot submitted by the UI thread without locking GPU rendering.
#[derive(Debug, Clone)]
pub struct RenderSceneSnapshot {
    /// Canvas resolution & framerate configuration.
    pub canvas: CanvasConfig,
    /// Current scenes (including nested scenes and filters).
    pub scenes: Vec<Scene>,
    /// Live Program scene identifier.
    pub program_scene_id: Option<SceneId>,
    /// Optional Studio Mode Preview scene identifier.
    pub preview_scene_id: Option<SceneId>,
    /// Enables off-screen Multiview thumbnail passes when open.
    pub multiview_open: bool,
    /// Set to `true` when audio channels exist so UI repaint stays responsive at 60 Hz.
    pub has_audio_channels: bool,
}

/// Asynchronous feedback published back from the render thread to the UI thread.
pub struct RenderFeedback {
    /// Updated natural sizes across all items.
    pub size_lookup: SourceSizeLookup,
    /// Live capture lifecycle states and FPS/backing diagnostics.
    pub capture_snapshot: CaptureSnapshot,
    /// Newly updated portal restore tokens to persist in `StudioProject`.
    pub updated_restore_tokens: Vec<(SourceId, String)>,
    /// Sources that just received their initial video frame (eligible for auto-fit).
    pub newly_ready_sources: Vec<SourceId>,
    /// First non-fatal render or capture error message since last poll.
    pub error_message: Option<String>,
    /// Latest RGBA8 Program frame rendered on the isolated compositor GPU device.
    pub program_preview_frame: Option<ReadbackFrame>,
    /// Latest RGBA8 Studio Preview frame rendered on the isolated compositor GPU device.
    pub studio_preview_frame: Option<ReadbackFrame>,
    /// Latest RGBA8 Multiview thumbnail frames keyed by scene ID.
    pub multiview_frames: HashMap<SceneId, ReadbackFrame>,
    /// Active WGSL custom shader / luma mask validation errors keyed by path.
    pub shader_errors: HashMap<PathBuf, String>,
}

enum RenderCommand {
    TriggerTransition(TransitionConfig),
    RestartCapture(SourceId),
    RestartMedia(SourceId),
    AttachOutput {
        sink: OutputVideoSink,
        frame_interval: Duration,
        started_at: Instant,
    },
    DetachOutput,
    TakeMediaAudio {
        source_id: SourceId,
        label: String,
        reply: mpsc::SyncSender<Option<RingAudioSource>>,
    },
    Shutdown,
}

#[derive(Default)]
struct PreviewRecyclePool {
    program: Vec<Vec<u8>>,
    studio: Vec<Vec<u8>>,
    multiview: HashMap<SceneId, Vec<Vec<u8>>>,
}

/// Handle to the decoupled background render clock thread (`"vexs-render-clock"`).
pub struct RenderWorker {
    latest_snapshot: Arc<Mutex<Option<RenderSceneSnapshot>>>,
    cmd_tx: Option<mpsc::Sender<RenderCommand>>,
    stop_flag: Arc<AtomicBool>,
    telemetry: Arc<AtomicCompositorTelemetry>,
    feedback: Arc<Mutex<RenderFeedbackState>>,
    preview_recycle_pool: Arc<Mutex<PreviewRecyclePool>>,
    thread: Option<JoinHandle<()>>,
}

struct RenderFeedbackState {
    size_lookup: SourceSizeLookup,
    capture_snapshot: CaptureSnapshot,
    updated_restore_tokens: Vec<(SourceId, String)>,
    newly_ready_sources: Vec<SourceId>,
    error_message: Option<String>,
    program_preview_frame: Option<ReadbackFrame>,
    studio_preview_frame: Option<ReadbackFrame>,
    multiview_frames: HashMap<SceneId, ReadbackFrame>,
    shader_errors: HashMap<PathBuf, String>,
}

impl RenderWorker {
    /// Starts the dedicated high-precision compositor, capture, GPU YUV readback, and encoder feed loop.
    #[must_use]
    pub fn start(
        device: wgpu::Device,
        queue: wgpu::Queue,
        wake_ctx: egui::Context,
        initial_snapshot: RenderSceneSnapshot,
        compositor: Compositor,
    ) -> Self {
        let initial_sizes = compositor.collect_natural_sizes(&initial_snapshot.scenes);
        let initial_output_size = compositor.output_size();

        let latest_snapshot = Arc::new(Mutex::new(Some(initial_snapshot)));
        let (cmd_tx, cmd_rx) = mpsc::channel::<RenderCommand>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let telemetry = Arc::new(AtomicCompositorTelemetry::default());
        let feedback = Arc::new(Mutex::new(RenderFeedbackState {
            size_lookup: SourceSizeLookup {
                sizes: initial_sizes,
                output_size: initial_output_size,
            },
            capture_snapshot: CaptureSnapshot::default(),
            updated_restore_tokens: Vec::new(),
            newly_ready_sources: Vec::new(),
            error_message: None,
            program_preview_frame: None,
            studio_preview_frame: None,
            multiview_frames: HashMap::new(),
            shader_errors: HashMap::new(),
        }));
        let preview_recycle_pool = Arc::new(Mutex::new(PreviewRecyclePool::default()));

        let t_snap = Arc::clone(&latest_snapshot);
        let t_stop = Arc::clone(&stop_flag);
        let t_tel = Arc::clone(&telemetry);
        let t_fb = Arc::clone(&feedback);
        let t_pool = Arc::clone(&preview_recycle_pool);

        let handle = std::thread::Builder::new()
            .name("vexs-render-clock".to_owned())
            .spawn(move || {
                run_render_clock(
                    device, queue, wake_ctx, compositor, t_snap, cmd_rx, t_stop, t_tel, t_fb,
                    t_pool,
                );
            })
            .ok();

        Self {
            latest_snapshot,
            cmd_tx: Some(cmd_tx),
            stop_flag,
            telemetry,
            feedback,
            preview_recycle_pool,
            thread: handle,
        }
    }

    /// Publishes an updated scene/canvas snapshot for the render loop without blocking UI.
    pub fn update_snapshot(&self, snapshot: RenderSceneSnapshot) {
        if let Ok(mut guard) = self.latest_snapshot.lock() {
            *guard = Some(snapshot);
        }
    }

    /// Triggers a Cut or Crossfade GPU transition on the render thread.
    pub fn trigger_transition(&self, config: TransitionConfig) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(RenderCommand::TriggerTransition(config));
        }
    }

    /// Requests restarting screencast/webcam portal selection for `source_id`.
    pub fn restart_capture(&self, source_id: SourceId) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(RenderCommand::RestartCapture(source_id));
        }
    }

    /// Requests restarting local media playback for `source_id`.
    pub fn restart_media(&self, source_id: SourceId) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(RenderCommand::RestartMedia(source_id));
        }
    }

    /// Attaches an active [`OutputVideoSink`] so rendered frames stream straight to FFmpeg
    /// regardless of UI thread stalls.
    pub fn attach_output(
        &self,
        sink: OutputVideoSink,
        frame_interval: Duration,
        started_at: Instant,
    ) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(RenderCommand::AttachOutput {
                sink,
                frame_interval,
                started_at,
            });
        }
    }

    /// Detaches any active encoder sink cleanly.
    pub fn detach_output(&self) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(RenderCommand::DetachOutput);
        }
    }

    /// Transfers the audio stream of a newly spawned `MediaFile` source to the audio mixer.
    pub fn take_media_audio_source(
        &self,
        source_id: SourceId,
        label: &str,
    ) -> Option<RingAudioSource> {
        let tx = self.cmd_tx.as_ref()?;
        let (reply, rx) = mpsc::sync_channel(1);
        tx.send(RenderCommand::TakeMediaAudio {
            source_id,
            label: label.to_owned(),
            reply,
        })
        .ok()?;
        rx.recv_timeout(Duration::from_millis(250)).ok().flatten()
    }

    /// Returns lock-free compositor FPS, GPU/CPU frame duration, budget, and drop metrics.
    #[must_use]
    pub fn telemetry(&self) -> CompositorTelemetry {
        self.telemetry.snapshot()
    }

    /// Polls cached natural sizes, capture stats, token updates, and latest UI preview frames.
    pub fn poll_feedback(&self) -> Option<RenderFeedback> {
        let mut guard = self.feedback.try_lock().ok()?;
        Some(RenderFeedback {
            size_lookup: guard.size_lookup.clone(),
            capture_snapshot: guard.capture_snapshot.clone(),
            updated_restore_tokens: std::mem::take(&mut guard.updated_restore_tokens),
            newly_ready_sources: std::mem::take(&mut guard.newly_ready_sources),
            error_message: guard.error_message.take(),
            program_preview_frame: guard.program_preview_frame.take(),
            studio_preview_frame: guard.studio_preview_frame.take(),
            multiview_frames: std::mem::take(&mut guard.multiview_frames),
            shader_errors: guard.shader_errors.clone(),
        })
    }

    /// Returns a consumed Program UI preview buffer back to the render thread's staging pool.
    pub fn recycle_program_buffer(&self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if let Ok(mut pool) = self.preview_recycle_pool.try_lock()
            && pool.program.len() < 6
        {
            pool.program.push(buf);
        }
    }

    /// Returns a consumed Studio Preview UI buffer back to the render thread's staging pool.
    pub fn recycle_studio_buffer(&self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if let Ok(mut pool) = self.preview_recycle_pool.try_lock()
            && pool.studio.len() < 6
        {
            pool.studio.push(buf);
        }
    }

    /// Returns a consumed Multiview UI thumbnail buffer back to the render thread's staging pool.
    pub fn recycle_multiview_buffer(&self, scene_id: SceneId, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if let Ok(mut pool) = self.preview_recycle_pool.try_lock() {
            let entry = pool.multiview.entry(scene_id).or_default();
            if entry.len() < 4 {
                entry.push(buf);
            }
        }
    }

    /// Stops all captures/media and joins the render clock thread cleanly on exit.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(RenderCommand::Shutdown);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct AttachedOutput {
    sink: OutputVideoSink,
    frame_interval: Duration,
    started_at: Instant,
    next_schedule: Instant,
}

#[allow(clippy::too_many_arguments)]
fn run_render_clock(
    device: wgpu::Device,
    queue: wgpu::Queue,
    wake_ctx: egui::Context,
    mut compositor: Compositor,
    latest_snapshot: Arc<Mutex<Option<RenderSceneSnapshot>>>,
    cmd_rx: mpsc::Receiver<RenderCommand>,
    stop_flag: Arc<AtomicBool>,
    telemetry: Arc<AtomicCompositorTelemetry>,
    feedback: Arc<Mutex<RenderFeedbackState>>,
    preview_recycle_pool: Arc<Mutex<PreviewRecyclePool>>,
) {
    let mut capture_manager = CaptureManager::new();
    let mut media_manager = MediaManager::default();
    let mut readback = AsyncFrameReadback::new_with_gpu(&device, 3);
    let mut program_preview_rb = AsyncFrameReadback::new(2);
    let mut studio_preview_rb = AsyncFrameReadback::new(2);
    let mut multiview_rbs: HashMap<SceneId, AsyncFrameReadback> = HashMap::new();
    let mut attached_output: Option<AttachedOutput> = None;

    let mut active_state = latest_snapshot
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_else(|| RenderSceneSnapshot {
            canvas: CanvasConfig::default(),
            scenes: Vec::new(),
            program_scene_id: None,
            preview_scene_id: None,
            multiview_open: false,
            has_audio_channels: false,
        });

    let mut known_tokens: HashMap<SourceId, String> = HashMap::new();
    let mut smoothed_frame_us: f64 = 0.0;
    let mut fps_win_start = Instant::now();
    let mut fps_win_frames = 0_u32;
    let mut prev_readback_drops = 0_u64;
    let mut last_ui_wake = Instant::now();
    let mut last_preview_copy = Instant::now() - Duration::from_secs(1);
    let mut last_mv_copy = Instant::now() - Duration::from_secs(1);
    let mut preview_seq = 0_u64;
    let mut snapshot_refresh_frames: u8 = 4;
    let mut ui_wake_pending: u8 = 4;
    let mut next_deadline = Instant::now();

    while !stop_flag.load(Ordering::Acquire) {
        let tick_start = Instant::now();

        // 1. Absorb latest UI project snapshot if updated.
        if let Ok(mut guard) = latest_snapshot.try_lock()
            && let Some(new_snap) = guard.take()
        {
            // Keep locally acquired portal tokens until UI acknowledges them.
            active_state = new_snap;
            snapshot_refresh_frames = 4;
            ui_wake_pending = 4;
            for scene in &mut active_state.scenes {
                for item in &mut scene.items {
                    if let SourceKind::ScreenCapture { restore_token, .. } = &mut item.kind
                        && restore_token.is_none()
                        && let Some(known) = known_tokens.get(&item.id)
                    {
                        *restore_token = Some(known.clone());
                    }
                }
            }
        }

        // 2. Process control commands without waiting on UI events.
        let mut quit = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                RenderCommand::TriggerTransition(cfg) => {
                    compositor.trigger_transition(&device, &queue, cfg);
                    snapshot_refresh_frames = 4;
                    ui_wake_pending = 4;
                }
                RenderCommand::RestartCapture(id) => {
                    capture_manager.restart(id);
                }
                RenderCommand::RestartMedia(id) => {
                    media_manager.restart(id);
                }
                RenderCommand::AttachOutput {
                    sink,
                    frame_interval,
                    started_at,
                } => {
                    let rb_fmt = match sink.preferred_format() {
                        EncodedVideoFormat::Rgba8 => ReadbackPixelFormat::Rgba8,
                        EncodedVideoFormat::Yuv420p => ReadbackPixelFormat::Yuv420p,
                        EncodedVideoFormat::Nv12 => ReadbackPixelFormat::Nv12,
                    };
                    readback.preallocate(
                        &device,
                        active_state.canvas.width,
                        active_state.canvas.height,
                        rb_fmt,
                    );
                    attached_output = Some(AttachedOutput {
                        sink,
                        frame_interval,
                        started_at,
                        next_schedule: Instant::now(),
                    });
                }
                RenderCommand::DetachOutput => {
                    attached_output = None;
                }
                RenderCommand::TakeMediaAudio {
                    source_id,
                    label,
                    reply,
                } => {
                    let src = media_manager.take_audio_source(source_id, &label);
                    let _ = reply.send(src);
                }
                RenderCommand::Shutdown => {
                    quit = true;
                }
            }
        }
        if quit || stop_flag.load(Ordering::Acquire) {
            break;
        }

        // 3. Synchronize static resources & ingest fresh capture/media frames to GPU.
        let mut tick_error: Option<String> = None;

        let load_errors =
            compositor.sync_all_scenes_resources(&device, &queue, &active_state.scenes);
        if let Some((_, first_err)) = load_errors.first() {
            tick_error = Some(format!("Erreur ressource : {first_err}"));
        }

        let cap_tick =
            capture_manager.tick_scenes(&mut active_state.scenes, &mut compositor, &device, &queue);
        let (media_frame, media_playing, media_ready, media_err) =
            media_manager.tick_scenes(&active_state.scenes, &mut compositor, &device, &queue);

        let mut token_updates = Vec::new();
        for scene in &active_state.scenes {
            for item in &scene.items {
                if let SourceKind::ScreenCapture {
                    restore_token: Some(tok),
                    ..
                } = &item.kind
                    && known_tokens.get(&item.id) != Some(tok)
                {
                    known_tokens.insert(item.id, tok.clone());
                    token_updates.push((item.id, tok.clone()));
                }
            }
        }

        if tick_error.is_none() {
            tick_error = cap_tick.error_message.or(media_err);
        }

        // 4. Composite all visible scenes, nested passes, transitions, and multiview.
        let program_id = active_state
            .program_scene_id
            .filter(|id| active_state.scenes.iter().any(|s| s.id == *id))
            .or_else(|| active_state.scenes.first().map(|s| s.id));

        if let Some(prog_id) = program_id
            && let Err(err) = compositor.render_studio_frame_with_multiview(
                &device,
                &queue,
                &active_state.canvas,
                &active_state.scenes,
                prog_id,
                active_state.preview_scene_id,
                active_state.multiview_open,
            )
        {
            error!(error = %err, "compositor render failed");
            if tick_error.is_none() {
                tick_error = Some(format!("Erreur rendu GPU : {err}"));
            }
        }

        // 5. Non-blocking GPU YUV conversion + rotating readback ring-buffer into encoder.
        let mut encoder_active = false;
        if let Some(out) = attached_output.as_mut() {
            encoder_active = true;
            while let Some(recycled_buf) = out.sink.try_recv_recycled_buffer() {
                readback.recycle(recycled_buf);
            }

            while let Some(done_frame) = readback.try_collect_frame(&device) {
                let fmt = match done_frame.format {
                    ReadbackPixelFormat::Rgba8 => EncodedVideoFormat::Rgba8,
                    ReadbackPixelFormat::Yuv420p => EncodedVideoFormat::Yuv420p,
                    ReadbackPixelFormat::Nv12 => EncodedVideoFormat::Nv12,
                };
                let _pushed = out.sink.try_push_video_frame(EncodedVideoInput {
                    width: done_frame.width,
                    height: done_frame.height,
                    timestamp_ns: done_frame.timestamp_ns,
                    format: fmt,
                    data: done_frame.data,
                });
            }

            let now = Instant::now();
            if now >= out.next_schedule {
                let [w, h] = compositor.output_size();
                let ts_ns = out.started_at.elapsed().as_nanos() as u64;
                let req_fmt = match out.sink.preferred_format() {
                    EncodedVideoFormat::Rgba8 => ReadbackPixelFormat::Rgba8,
                    EncodedVideoFormat::Yuv420p => ReadbackPixelFormat::Yuv420p,
                    EncodedVideoFormat::Nv12 => ReadbackPixelFormat::Nv12,
                };
                if readback.schedule_copy_with_format(
                    &device,
                    &queue,
                    compositor.output_texture(),
                    Some(compositor.output_view()),
                    w,
                    h,
                    ts_ns,
                    req_fmt,
                ) {
                    out.next_schedule += out.frame_interval;
                    if now > out.next_schedule + out.frame_interval {
                        out.next_schedule = now + out.frame_interval;
                    }
                }
            }
        }

        // 5b. Non-blocking RGBA8 preview bridge from dedicated compositor GPU device -> UI device.
        if let Ok(mut pool) = preview_recycle_pool.try_lock() {
            for buf in pool.program.drain(..) {
                program_preview_rb.recycle(buf);
            }
            for buf in pool.studio.drain(..) {
                studio_preview_rb.recycle(buf);
            }
            for (scene_id, bufs) in &mut pool.multiview {
                if let Some(rb) = multiview_rbs.get_mut(scene_id) {
                    for buf in bufs.drain(..) {
                        rb.recycle(buf);
                    }
                } else {
                    bufs.clear();
                }
            }
            pool.multiview.retain(|id, _| {
                active_state.multiview_open && active_state.scenes.iter().any(|s| s.id == *id)
            });
        }

        let mut latest_program_preview: Option<ReadbackFrame> = None;
        while let Some(frame) = program_preview_rb.try_collect_frame(&device) {
            if let Some(prev) = latest_program_preview.replace(frame) {
                program_preview_rb.recycle(prev.data);
            }
        }

        let mut latest_studio_preview: Option<ReadbackFrame> = None;
        while let Some(frame) = studio_preview_rb.try_collect_frame(&device) {
            if let Some(prev) = latest_studio_preview.replace(frame) {
                studio_preview_rb.recycle(prev.data);
            }
        }

        let mut latest_multiview_frames: HashMap<SceneId, ReadbackFrame> = HashMap::new();
        if active_state.multiview_open {
            multiview_rbs.retain(|id, _| active_state.scenes.iter().any(|s| s.id == *id));
            for (scene_id, rb) in &mut multiview_rbs {
                while let Some(frame) = rb.try_collect_frame(&device) {
                    if let Some(prev) = latest_multiview_frames.insert(*scene_id, frame) {
                        rb.recycle(prev.data);
                    }
                }
            }
        } else {
            multiview_rbs.clear();
        }

        let received_any_frame = cap_tick.received_any_frame || media_frame;
        let has_watched_text = program_id
            .and_then(|id| active_state.scenes.iter().find(|s| s.id == id))
            .is_some_and(|s| compositor.has_watched_text_sources(s));
        let preview_active_motion = snapshot_refresh_frames > 0
            || received_any_frame
            || compositor.is_transitioning()
            || media_playing
            || cap_tick.has_live_captures
            || has_watched_text;

        if preview_active_motion || last_preview_copy.elapsed() >= Duration::from_millis(200) {
            let [w, h] = compositor.output_size();
            preview_seq = preview_seq.wrapping_add(1);
            let _ = program_preview_rb.schedule_copy(
                &device,
                &queue,
                compositor.output_texture(),
                w,
                h,
                preview_seq,
            );
            if active_state.preview_scene_id.is_some() {
                let _ = studio_preview_rb.schedule_copy(
                    &device,
                    &queue,
                    compositor.preview_texture(),
                    w,
                    h,
                    preview_seq,
                );
            }
            snapshot_refresh_frames = snapshot_refresh_frames.saturating_sub(1);
            last_preview_copy = Instant::now();
        }

        if active_state.multiview_open
            && (snapshot_refresh_frames > 0 || last_mv_copy.elapsed() >= Duration::from_millis(33))
        {
            let [mw, mh] = compositor.multiview_size();
            for scene in &active_state.scenes {
                if let Some(mv_tex) = compositor.multiview_texture(scene.id) {
                    preview_seq = preview_seq.wrapping_add(1);
                    let rb = multiview_rbs
                        .entry(scene.id)
                        .or_insert_with(|| AsyncFrameReadback::new(2));
                    let _ = rb.schedule_copy(&device, &queue, mv_tex, mw, mh, preview_seq);
                }
            }
            last_mv_copy = Instant::now();
        }

        let collected_preview = latest_program_preview.is_some()
            || latest_studio_preview.is_some()
            || !latest_multiview_frames.is_empty();

        // 6. Measure render/readback timing & update lock-free telemetry atomics.
        let target_interval = Duration::from_secs_f64(
            f64::from(active_state.canvas.fps_den.max(1))
                / f64::from(active_state.canvas.fps_num.max(1)),
        );
        let budget_us = target_interval.as_micros().min(u128::from(u32::MAX)) as u32;
        telemetry
            .frame_budget_us
            .store(budget_us, Ordering::Relaxed);

        let tick_us = tick_start.elapsed().as_micros() as f64;
        smoothed_frame_us = if smoothed_frame_us == 0.0 {
            tick_us
        } else {
            smoothed_frame_us * 0.85 + tick_us * 0.15
        };
        telemetry
            .frame_time_us
            .store(smoothed_frame_us.round() as u32, Ordering::Relaxed);

        let rb_stats = readback.stats();
        telemetry
            .in_flight_slots
            .store(rb_stats.in_flight_slots as u32, Ordering::Relaxed);
        let new_rb_drops = rb_stats
            .dropped_backpressure
            .saturating_sub(prev_readback_drops);
        prev_readback_drops = rb_stats.dropped_backpressure;
        telemetry
            .readback_drops
            .store(rb_stats.dropped_backpressure, Ordering::Relaxed);
        if new_rb_drops > 0 {
            telemetry
                .compositor_dropped_frames
                .fetch_add(new_rb_drops, Ordering::Relaxed);
        }

        fps_win_frames += 1;
        let fps_elapsed = fps_win_start.elapsed();
        if fps_elapsed >= Duration::from_millis(500) {
            let measured = fps_win_frames as f32 / fps_elapsed.as_secs_f32();
            telemetry
                .measured_fps_tenths
                .store((measured.max(0.0) * 10.0).round() as u32, Ordering::Relaxed);
            fps_win_frames = 0;
            fps_win_start = Instant::now();
        }

        // 7. Publish lightweight UI feedback snapshot (non-blocking try_lock).
        if let Ok(mut fb) = feedback.try_lock() {
            fb.size_lookup = SourceSizeLookup {
                sizes: compositor.collect_natural_sizes(&active_state.scenes),
                output_size: compositor.output_size(),
            };
            fb.capture_snapshot = capture_manager.snapshot();
            fb.updated_restore_tokens.extend(token_updates);
            fb.newly_ready_sources.extend(cap_tick.newly_ready_sources);
            fb.newly_ready_sources.extend(media_ready);
            if fb.error_message.is_none() {
                fb.error_message = tick_error;
            }
            if let Some(frame) = latest_program_preview.take()
                && let Some(prev) = fb.program_preview_frame.replace(frame)
            {
                program_preview_rb.recycle(prev.data);
            }
            if let Some(frame) = latest_studio_preview.take()
                && let Some(prev) = fb.studio_preview_frame.replace(frame)
            {
                studio_preview_rb.recycle(prev.data);
            }
            if active_state.multiview_open {
                for (scene_id, frame) in latest_multiview_frames.drain() {
                    if let Some(prev) = fb.multiview_frames.insert(scene_id, frame)
                        && let Some(rb) = multiview_rbs.get_mut(&scene_id)
                    {
                        rb.recycle(prev.data);
                    }
                }
            } else {
                for (scene_id, prev) in fb.multiview_frames.drain() {
                    if let Some(rb) = multiview_rbs.get_mut(&scene_id) {
                        rb.recycle(prev.data);
                    }
                }
            }
            fb.shader_errors = compositor.shader_errors().clone();
        } else {
            if let Some(prev) = latest_program_preview {
                program_preview_rb.recycle(prev.data);
            }
            if let Some(prev) = latest_studio_preview {
                studio_preview_rb.recycle(prev.data);
            }
            for (scene_id, prev) in latest_multiview_frames {
                if let Some(rb) = multiview_rbs.get_mut(&scene_id) {
                    rb.recycle(prev.data);
                }
            }
        }

        // Wake eframe UI only as needed; UI delays never stall the compositor clock above.
        let periodic_ui_tick = (cap_tick.has_live_captures
            || media_playing
            || encoder_active
            || active_state.has_audio_channels)
            && last_ui_wake.elapsed() >= Duration::from_millis(16);
        let preview_wake = collected_preview
            && (ui_wake_pending > 0
                || received_any_frame
                || compositor.is_transitioning()
                || active_state.multiview_open
                || has_watched_text);
        if preview_wake {
            ui_wake_pending = ui_wake_pending.saturating_sub(1);
        }
        if preview_wake || periodic_ui_tick {
            wake_ctx.request_repaint();
            last_ui_wake = Instant::now();
        }

        // 8. Hybrid sleep + sub-ms spin/yield pacing for rock-steady 60/120 FPS cadence.
        next_deadline += target_interval;
        let now = Instant::now();
        if now > next_deadline + target_interval {
            // Count missed frame slots only when a genuine budget overrun occurs.
            let missed = ((now - next_deadline).as_secs_f64() / target_interval.as_secs_f64())
                .floor() as u64;
            if missed > 0 {
                telemetry
                    .compositor_dropped_frames
                    .fetch_add(missed, Ordering::Relaxed);
            }
            next_deadline = now + target_interval;
        }

        let remaining = next_deadline.saturating_duration_since(now);
        if remaining > Duration::from_millis(2) {
            std::thread::sleep(remaining - Duration::from_millis(2));
        }
        while Instant::now() < next_deadline {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            std::hint::spin_loop();
        }
    }

    media_manager.stop_all();
    capture_manager.stop_all();
}
