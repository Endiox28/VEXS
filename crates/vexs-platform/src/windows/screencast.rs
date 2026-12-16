//! Windows 11 screen & window capture via Windows.Graphics.Capture (`windows-capture`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tracing::{info, warn};
use windows_capture::capture::{CaptureControl, Context, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::InternalCaptureControl;
use windows_capture::graphics_capture_picker::{Error as PickerError, GraphicsCapturePicker};
use windows_capture::monitor::Monitor;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    GraphicsCaptureItemType, MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

use crate::error::{PlatformError, Result};
use crate::video::{
    AtomicCaptureStats, CaptureState, CaptureStats, LatestFrameMailbox, PixelFormat,
    ScreenCaptureConfig, ScreenCaptureTargetInfo, ScreenCaptureTargetKind, VideoCaptureSource,
    VideoFrame,
};

/// Enumerates connected monitors and capturable top-level windows on Windows.
pub fn enumerate_screen_targets() -> Result<Vec<ScreenCaptureTargetInfo>> {
    let mut targets = Vec::new();

    match Monitor::enumerate() {
        Ok(monitors) => {
            for (i, mon) in monitors.into_iter().enumerate() {
                let fallback_idx = i + 1;
                let idx = mon.index().unwrap_or(fallback_idx);
                let name = mon
                    .name()
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("Écran #{idx}"));
                let width = mon.width().unwrap_or(0);
                let height = mon.height().unwrap_or(0);
                targets.push(ScreenCaptureTargetInfo {
                    id: format!("monitor:{idx}"),
                    name,
                    kind: ScreenCaptureTargetKind::Monitor,
                    width,
                    height,
                });
            }
        }
        Err(err) => {
            warn!(error = %err, "failed to enumerate Windows monitors");
        }
    }

    match Window::enumerate() {
        Ok(windows) => {
            for win in windows {
                let Ok(title) = win.title() else {
                    continue;
                };
                if title.trim().is_empty() {
                    continue;
                }
                let proc_suffix = win
                    .process_name()
                    .ok()
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| format!(" ({p})"))
                    .unwrap_or_default();
                let width = u32::try_from(win.width().unwrap_or(0).max(0)).unwrap_or(0);
                let height = u32::try_from(win.height().unwrap_or(0).max(0)).unwrap_or(0);
                targets.push(ScreenCaptureTargetInfo {
                    id: format!("window:{title}"),
                    name: format!("{title}{proc_suffix}"),
                    kind: ScreenCaptureTargetKind::Window,
                    width,
                    height,
                });
            }
        }
        Err(err) => {
            warn!(error = %err, "failed to enumerate Windows top-level windows");
        }
    }

    Ok(targets)
}

/// Windows Graphics Capture implementation of [`VideoCaptureSource`].
pub struct WindowsScreenCapture {
    config: ScreenCaptureConfig,
    label: String,
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    restore_token: Arc<Mutex<Option<String>>>,
    stop_requested: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl WindowsScreenCapture {
    /// Creates an unstarted Windows screen/window capture source.
    #[must_use]
    pub fn new(config: ScreenCaptureConfig) -> Self {
        let initial_token = config.restore_token.clone();
        Self {
            config,
            label: "Windows Screen/Window (WGC)".to_owned(),
            mailbox: LatestFrameMailbox::new(),
            state: Arc::new(Mutex::new(CaptureState::Stopped)),
            stats: Arc::new(AtomicCaptureStats::default()),
            restore_token: Arc::new(Mutex::new(initial_token)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            worker: None,
        }
    }
}

impl VideoCaptureSource for WindowsScreenCapture {
    fn start(&mut self) -> Result<()> {
        self.stop();
        self.stop_requested.store(false, Ordering::SeqCst);
        self.stats.set_fps(0.0);
        set_state(&self.state, CaptureState::Starting);

        let config = self.config.clone();
        let mailbox = self.mailbox.clone();
        let state = Arc::clone(&self.state);
        let stats = Arc::clone(&self.stats);
        let restore_token = Arc::clone(&self.restore_token);
        let stop_requested = Arc::clone(&self.stop_requested);

        let handle = std::thread::Builder::new()
            .name("vexs-wgc-capture".to_owned())
            .spawn(move || {
                if let Err(err) = run_wgc_worker(
                    &config,
                    mailbox,
                    Arc::clone(&state),
                    Arc::clone(&stats),
                    restore_token,
                    stop_requested,
                ) {
                    warn!(error = %err, "Windows WGC capture stopped with error");
                    set_state(&state, CaptureState::Error(err.to_string()));
                } else {
                    set_state(&state, CaptureState::Stopped);
                }
                stats.set_fps(0.0);
            })?;

        self.worker = Some(handle);
        Ok(())
    }

    fn stop(&mut self) {
        self.stop_requested.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.stats.set_fps(0.0);
        set_state(&self.state, CaptureState::Stopped);
    }

    fn state(&self) -> CaptureState {
        self.state.lock().map_or_else(
            |_| CaptureState::Error("state lock poisoned".to_owned()),
            |g| g.clone(),
        )
    }

    fn try_recv_frame(&mut self) -> Option<VideoFrame> {
        self.mailbox.try_take()
    }

    fn recycle_frame_buffer(&mut self, buffer: Vec<u8>) {
        self.mailbox.recycle(buffer);
    }

    fn stats(&self) -> CaptureStats {
        self.stats.snapshot()
    }

    fn restore_token(&self) -> Option<String> {
        self.restore_token.lock().ok().and_then(|g| g.clone())
    }

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for WindowsScreenCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set_state(slot: &Arc<Mutex<CaptureState>>, next: CaptureState) {
    if let Ok(mut guard) = slot.lock() {
        *guard = next;
    }
}

#[derive(Clone)]
struct WgcFlags {
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    stop_requested: Arc<AtomicBool>,
}

struct WgcCaptureHandler {
    flags: WgcFlags,
    start_instant: Instant,
    fps_window_start: Instant,
    fps_window_frames: u32,
    scratch: Vec<u8>,
}

impl GraphicsCaptureApiHandler for WgcCaptureHandler {
    type Flags = WgcFlags;
    type Error = PlatformError;

    fn new(ctx: Context<Self::Flags>) -> std::result::Result<Self, Self::Error> {
        set_state(&ctx.flags.state, CaptureState::Active);
        let now = Instant::now();
        Ok(Self {
            flags: ctx.flags,
            start_instant: now,
            fps_window_start: now,
            fps_window_frames: 0,
            scratch: Vec::new(),
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        capture_control: InternalCaptureControl,
    ) -> std::result::Result<(), Self::Error> {
        if self.flags.stop_requested.load(Ordering::Acquire) {
            capture_control.stop();
            return Ok(());
        }

        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return Ok(());
        }

        let mut frame_buffer = frame
            .buffer()
            .map_err(|err| PlatformError::Portal(format!("WGC frame buffer error: {err}")))?;
        let byte_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut out_buf = self.flags.mailbox.take_scratch(byte_len);
        out_buf.resize(byte_len, 0);

        let src_bytes = frame_buffer.as_nopadding_buffer(&mut self.scratch);
        let copy_len = byte_len.min(src_bytes.len());
        out_buf[..copy_len].copy_from_slice(&src_bytes[..copy_len]);

        self.flags
            .stats
            .set_stream_format(width, height, "WGC-RGBA8".to_owned());
        set_state(&self.flags.state, CaptureState::Active);

        self.flags.mailbox.publish(VideoFrame {
            width,
            height,
            stride_bytes: width * 4,
            format: PixelFormat::Rgba8,
            timestamp_ns: self.start_instant.elapsed().as_nanos() as u64,
            data: out_buf,
        });

        self.fps_window_frames += 1;
        let elapsed = self.fps_window_start.elapsed();
        if elapsed >= Duration::from_millis(500) {
            let measured = self.fps_window_frames as f32 / elapsed.as_secs_f32();
            self.flags.stats.set_fps(measured);
            self.fps_window_frames = 0;
            self.fps_window_start = Instant::now();
        }

        Ok(())
    }

    fn on_closed(&mut self) -> std::result::Result<(), Self::Error> {
        set_state(&self.flags.state, CaptureState::Stopped);
        Ok(())
    }
}

fn build_settings<T: TryInto<GraphicsCaptureItemType>>(
    item: T,
    show_cursor: bool,
    flags: WgcFlags,
) -> Settings<WgcFlags, T> {
    let cursor = if show_cursor {
        CursorCaptureSettings::WithCursor
    } else {
        CursorCaptureSettings::WithoutCursor
    };
    Settings::new(
        item,
        cursor,
        DrawBorderSettings::WithoutBorder,
        SecondaryWindowSettings::Default,
        MinimumUpdateIntervalSettings::Default,
        DirtyRegionSettings::Default,
        ColorFormat::Rgba8,
        flags,
    )
}

fn drive_free_threaded<T>(
    control: CaptureControl<WgcCaptureHandler, PlatformError>,
    stop_requested: &Arc<AtomicBool>,
) -> Result<()>
where
    T: TryInto<GraphicsCaptureItemType>,
{
    while !stop_requested.load(Ordering::Acquire) && !control.is_finished() {
        std::thread::sleep(Duration::from_millis(25));
    }
    if control.is_finished() {
        control
            .wait()
            .map_err(|err| PlatformError::Portal(format!("WGC capture error: {err}")))
    } else {
        control
            .stop()
            .map_err(|err| PlatformError::Portal(format!("WGC stop error: {err}")))
    }
}

fn run_wgc_worker(
    config: &ScreenCaptureConfig,
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    restore_token: Arc<Mutex<Option<String>>>,
    stop_requested: Arc<AtomicBool>,
) -> Result<()> {
    let flags = WgcFlags {
        mailbox,
        state: Arc::clone(&state),
        stats,
        stop_requested: Arc::clone(&stop_requested),
    };

    if let Some(target_spec) = config.restore_token.as_deref() {
        if let Some(idx_str) = target_spec.strip_prefix("monitor:")
            && let Ok(idx) = idx_str.trim().parse::<usize>()
        {
            let monitor = Monitor::from_index(idx)
                .map_err(|err| PlatformError::DeviceNotFound(format!("Moniteur #{idx}: {err}")))?;
            info!(monitor_index = idx, "starting Windows WGC monitor capture");
            let control = WgcCaptureHandler::start_free_threaded(build_settings(
                monitor,
                config.show_cursor,
                flags,
            ))
            .map_err(|err| PlatformError::Portal(format!("WGC start error: {err}")))?;
            return drive_free_threaded::<Monitor>(control, &stop_requested);
        }

        if let Some(title) = target_spec.strip_prefix("window:") {
            let window = Window::from_name(title)
                .or_else(|_| Window::from_contains_name(title))
                .map_err(|err| {
                    PlatformError::DeviceNotFound(format!("Fenêtre '{title}': {err}"))
                })?;
            info!(window = %title, "starting Windows WGC window capture");
            let control = WgcCaptureHandler::start_free_threaded(build_settings(
                window,
                config.show_cursor,
                flags,
            ))
            .map_err(|err| PlatformError::Portal(format!("WGC window start error: {err}")))?;
            return drive_free_threaded::<Window>(control, &stop_requested);
        }
    }

    match GraphicsCapturePicker::pick_item() {
        Ok(Some(picked)) => {
            if let Ok(mut tok) = restore_token.lock() {
                *tok = Some("primary".to_owned());
            }
            WgcCaptureHandler::start(build_settings(picked, config.show_cursor, flags))
                .map_err(|err| PlatformError::Portal(format!("WGC picker capture error: {err}")))?;
            Ok(())
        }
        Ok(None) | Err(PickerError::Canceled) => Err(PlatformError::Portal(
            "Sélection de capture Windows annulée".to_owned(),
        )),
        Err(err) => {
            warn!(error = %err, "GraphicsCapturePicker unavailable; falling back to primary monitor");
            let monitor = Monitor::primary()
                .map_err(|e| PlatformError::DeviceNotFound(format!("Moniteur principal: {e}")))?;
            if let Ok(mut tok) = restore_token.lock() {
                *tok = Some("monitor:1".to_owned());
            }
            let control = WgcCaptureHandler::start_free_threaded(build_settings(
                monitor,
                config.show_cursor,
                flags,
            ))
            .map_err(|e| PlatformError::Portal(format!("WGC primary monitor error: {e}")))?;
            drive_free_threaded::<Monitor>(control, &stop_requested)
        }
    }
}
