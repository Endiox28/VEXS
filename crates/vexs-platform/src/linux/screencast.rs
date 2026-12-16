//! Linux Wayland/X11 screen & window capture via XDG Desktop Portal (`ashpd`) and `pipewire`.

use std::io::Cursor;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ashpd::desktop::PersistMode;
use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};
use pipewire as pw;
use pw::properties::properties;
use pw::spa;
use spa::param::format::{MediaSubtype, MediaType};
use spa::param::format_utils;
use spa::param::video::{VideoFormat, VideoInfoRaw};
use spa::pod::Pod;
use tracing::{debug, info, warn};

use crate::error::{PlatformError, Result};
use crate::video::{
    AtomicCaptureStats, CaptureState, CaptureStats, LatestFrameMailbox, PixelFormat,
    ScreenCaptureConfig, VideoCaptureSource, VideoFrame,
};

/// Linux screen/window capture backed by `ashpd` and `pipewire`.
pub struct LinuxScreenCapture {
    config: ScreenCaptureConfig,
    label: String,
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    restore_token: Arc<Mutex<Option<String>>>,
    stop_tx: Arc<Mutex<Option<pw::channel::Sender<()>>>>,
    cancel_requested: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LinuxScreenCapture {
    /// Creates a new unstarted Linux screencast capture source.
    #[must_use]
    pub fn new(config: ScreenCaptureConfig) -> Self {
        let initial_token = config.restore_token.clone();
        Self {
            config,
            label: "Linux Screencast (PipeWire)".to_owned(),
            mailbox: LatestFrameMailbox::new(),
            state: Arc::new(Mutex::new(CaptureState::Stopped)),
            stats: Arc::new(AtomicCaptureStats::default()),
            restore_token: Arc::new(Mutex::new(initial_token)),
            stop_tx: Arc::new(Mutex::new(None)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
            worker: None,
        }
    }
}

impl VideoCaptureSource for LinuxScreenCapture {
    fn start(&mut self) -> Result<()> {
        self.stop();
        self.cancel_requested.store(false, Ordering::SeqCst);
        self.stats.set_fps(0.0);
        set_state(&self.state, CaptureState::Starting);

        let config = self.config.clone();
        let mailbox = self.mailbox.clone();
        let state = Arc::clone(&self.state);
        let stats = Arc::clone(&self.stats);
        let restore_token = Arc::clone(&self.restore_token);
        let stop_tx_slot = Arc::clone(&self.stop_tx);
        let cancel_requested = Arc::clone(&self.cancel_requested);

        let handle = std::thread::Builder::new()
            .name("vexs-pw-screencast".to_owned())
            .spawn(move || {
                if let Err(err) = run_screencast_worker(
                    &config,
                    &mailbox,
                    &state,
                    &stats,
                    &restore_token,
                    &stop_tx_slot,
                    &cancel_requested,
                ) {
                    warn!(error = %err, "PipeWire screencast worker stopped with error");
                    set_state(&state, CaptureState::Error(err.to_string()));
                } else if !matches!(
                    state.lock().ok().map(|g| g.clone()),
                    Some(CaptureState::Error(_))
                ) {
                    set_state(&state, CaptureState::Stopped);
                }
                stats.set_fps(0.0);
                if let Ok(mut guard) = stop_tx_slot.lock() {
                    *guard = None;
                }
            })?;

        self.worker = Some(handle);
        Ok(())
    }

    fn stop(&mut self) {
        self.cancel_requested.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.stop_tx.lock()
            && let Some(tx) = guard.as_ref()
        {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let current = self.state();
            if !matches!(current, CaptureState::Starting) {
                let _ = handle.join();
            }
        }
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

    fn restore_token(&self) -> Option<String> {
        self.restore_token
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    fn stats(&self) -> CaptureStats {
        self.stats.snapshot()
    }

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for LinuxScreenCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set_state(slot: &Arc<Mutex<CaptureState>>, next: CaptureState) {
    if let Ok(mut guard) = slot.lock() {
        *guard = next;
    }
}

struct PortalStreamInfo {
    node_id: u32,
    fd: OwnedFd,
    restore_token: Option<String>,
}

async fn open_portal_session(config: &ScreenCaptureConfig) -> Result<PortalStreamInfo> {
    let proxy = Screencast::new()
        .await
        .map_err(|err| PlatformError::Portal(err.to_string()))?;
    let session = proxy
        .create_session()
        .await
        .map_err(|err| PlatformError::Portal(err.to_string()))?;

    let mut source_types = SourceType::Monitor | SourceType::Window;
    if config.allow_monitors && !config.allow_windows {
        source_types = SourceType::Monitor.into();
    } else if config.allow_windows && !config.allow_monitors {
        source_types = SourceType::Window.into();
    }

    let cursor_mode = if config.show_cursor {
        CursorMode::Embedded
    } else {
        CursorMode::Hidden
    };

    proxy
        .select_sources(
            &session,
            cursor_mode,
            source_types,
            false,
            config.restore_token.as_deref(),
            PersistMode::ExplicitlyRevoked,
        )
        .await
        .map_err(|err| PlatformError::Portal(err.to_string()))?;

    let request = proxy
        .start(&session, None)
        .await
        .map_err(|err| PlatformError::Portal(err.to_string()))?;
    let streams = request
        .response()
        .map_err(|err| PlatformError::Portal(format!("sélection annulée ou refusée : {err}")))?;

    let first_stream = streams.streams().first().ok_or_else(|| {
        PlatformError::Portal("aucun flux vidéo retourné par le portail".to_owned())
    })?;

    let node_id = first_stream.pipe_wire_node_id();
    let new_token = streams.restore_token().map(ToOwned::to_owned);
    let fd = proxy
        .open_pipe_wire_remote(&session)
        .await
        .map_err(|err| PlatformError::Portal(err.to_string()))?;

    Ok(PortalStreamInfo {
        node_id,
        fd,
        restore_token: new_token,
    })
}

struct StreamUserData {
    format: VideoInfoRaw,
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    start_instant: Instant,
    fps_window_start: Instant,
    fps_window_frames: u32,
    backing_reported: Option<spa::buffer::DataType>,
}

fn run_screencast_worker(
    config: &ScreenCaptureConfig,
    mailbox: &LatestFrameMailbox,
    state: &Arc<Mutex<CaptureState>>,
    stats: &Arc<AtomicCaptureStats>,
    restore_token_slot: &Arc<Mutex<Option<String>>>,
    stop_tx_slot: &Arc<Mutex<Option<pw::channel::Sender<()>>>>,
    cancel_requested: &Arc<AtomicBool>,
) -> Result<()> {
    let portal = pollster::block_on(open_portal_session(config))?;
    if cancel_requested.load(Ordering::SeqCst) {
        return Ok(());
    }

    if let Some(token) = portal.restore_token
        && let Ok(mut guard) = restore_token_slot.lock()
    {
        *guard = Some(token);
    }

    pw::init();

    let mainloop = pw::main_loop::MainLoopRc::new(None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let core = context
        .connect_fd_rc(portal.fd, None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let (stop_tx, stop_rx) = pw::channel::channel::<()>();
    if let Ok(mut guard) = stop_tx_slot.lock() {
        *guard = Some(stop_tx);
    }

    let loop_for_quit = mainloop.clone();
    let _stop_listener = stop_rx.attach(mainloop.loop_(), move |_| {
        loop_for_quit.quit();
    });

    if cancel_requested.load(Ordering::SeqCst) {
        return Ok(());
    }

    let props = properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Screen",
    };

    let stream = pw::stream::StreamBox::new(&core, "vexs-screencast", props)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let user_data = StreamUserData {
        format: VideoInfoRaw::default(),
        mailbox: mailbox.clone(),
        state: Arc::clone(state),
        stats: Arc::clone(stats),
        start_instant: Instant::now(),
        fps_window_start: Instant::now(),
        fps_window_frames: 0,
        backing_reported: None,
    };

    let _listener = stream
        .add_local_listener_with_user_data(user_data)
        .state_changed(|_, data, _old, new| {
            debug!(?new, "PipeWire screencast state changed");
            match new {
                pw::stream::StreamState::Streaming => {
                    set_state(&data.state, CaptureState::Active);
                }
                pw::stream::StreamState::Paused => {
                    set_state(&data.state, CaptureState::Paused);
                }
                pw::stream::StreamState::Error(msg) => {
                    set_state(&data.state, CaptureState::Error(msg.to_owned()));
                }
                pw::stream::StreamState::Unconnected => {
                    set_state(&data.state, CaptureState::Stopped);
                }
                pw::stream::StreamState::Connecting => {}
            }
        })
        .param_changed(|_, data, id, param| {
            let Some(param) = param else {
                return;
            };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            let Ok((media_type, media_subtype)) = format_utils::parse_format(param) else {
                return;
            };
            if media_type != MediaType::Video || media_subtype != MediaSubtype::Raw {
                return;
            }
            if let Err(err) = data.format.parse(param) {
                warn!(error = ?err, "failed to parse PipeWire VideoInfoRaw");
                return;
            }
            data.stats.set_stream_format(
                data.format.size().width,
                data.format.size().height,
                format!("{:?}", data.format.format()),
            );
            info!(
                width = data.format.size().width,
                height = data.format.size().height,
                format = ?data.format.format(),
                "PipeWire screencast format negotiated"
            );
        })
        .process(|stream, data| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            let Some(pw_data) = datas.first_mut() else {
                return;
            };

            let width = data.format.size().width;
            let height = data.format.size().height;
            if width == 0 || height == 0 {
                return;
            }

            let chunk = pw_data.chunk();
            let offset = chunk.offset() as usize;
            let size = chunk.size() as usize;
            let raw_stride = chunk.stride();
            if size == 0 {
                return;
            }

            let data_type = pw_data.type_();
            let Some(mapped) = pw_data.data() else {
                return;
            };
            if data.backing_reported != Some(data_type) {
                data.backing_reported = Some(data_type);
                let kind_label = match data_type {
                    spa::buffer::DataType::DmaBuf => "DMA-BUF",
                    spa::buffer::DataType::MemFd => "MemFd",
                    spa::buffer::DataType::MemPtr => "MemPtr",
                    _ => "Raw",
                };
                data.stats.set_stream_format(
                    width,
                    height,
                    format!("{:?} ({kind_label})", data.format.format()),
                );
                info!(?data_type, "PipeWire screencast buffer backing active");
            }
            let end = offset.saturating_add(size);
            if end > mapped.len() {
                return;
            }
            let src_bytes = &mapped[offset..end];

            let pw_fmt = data.format.format();
            let timestamp_ns = data.start_instant.elapsed().as_nanos() as u64;

            if let Some(frame) = build_video_frame(
                pw_fmt,
                width,
                height,
                raw_stride,
                src_bytes,
                timestamp_ns,
                &data.mailbox,
            ) {
                data.mailbox.publish(frame);
                data.fps_window_frames += 1;
                let elapsed = data.fps_window_start.elapsed();
                if elapsed >= Duration::from_millis(500) {
                    let measured = data.fps_window_frames as f32 / elapsed.as_secs_f32();
                    data.stats.set_fps(measured);
                    data.fps_window_frames = 0;
                    data.fps_window_start = Instant::now();
                }
            }
        })
        .register()
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let format_pod = build_enum_format_pod()?;
    let pod = Pod::from_bytes(&format_pod).ok_or_else(|| {
        PlatformError::PipeWire("invalid serialized PipeWire format pod".to_owned())
    })?;
    let mut params = [pod];

    stream
        .connect(
            spa::utils::Direction::Input,
            Some(portal.node_id),
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    mainloop.run();
    Ok(())
}

fn build_enum_format_pod() -> Result<Vec<u8>> {
    let obj = spa::pod::object!(
        spa::utils::SpaTypes::ObjectParamFormat,
        spa::param::ParamType::EnumFormat,
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaType,
            Id,
            MediaType::Video
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::MediaSubtype,
            Id,
            MediaSubtype::Raw
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFormat,
            Choice,
            Enum,
            Id,
            VideoFormat::BGRx,
            VideoFormat::BGRx,
            VideoFormat::BGRA,
            VideoFormat::RGBx,
            VideoFormat::RGBA,
            VideoFormat::BGR,
            VideoFormat::RGB,
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            spa::utils::Rectangle {
                width: 1920,
                height: 1080
            },
            spa::utils::Rectangle {
                width: 1,
                height: 1
            },
            spa::utils::Rectangle {
                width: 8192,
                height: 8192
            }
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            spa::utils::Fraction { num: 60, denom: 1 },
            spa::utils::Fraction { num: 0, denom: 1 },
            spa::utils::Fraction { num: 240, denom: 1 }
        ),
    );

    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| {
        PlatformError::PipeWire(format!("failed to serialize SPA format pod: {err:?}"))
    })?;

    Ok(cursor.into_inner())
}

fn build_video_frame(
    pw_format: VideoFormat,
    width: u32,
    height: u32,
    raw_stride: i32,
    src: &[u8],
    timestamp_ns: u64,
    mailbox: &LatestFrameMailbox,
) -> Option<VideoFrame> {
    let min_4bpp_stride = width.checked_mul(4)?;
    let pixel_format = match pw_format {
        VideoFormat::BGRA => Some(PixelFormat::Bgra8),
        VideoFormat::BGRx => Some(PixelFormat::Bgrx8),
        VideoFormat::RGBA => Some(PixelFormat::Rgba8),
        VideoFormat::RGBx => Some(PixelFormat::Rgbx8),
        _ => None,
    };

    if let Some(fmt) = pixel_format {
        let src_stride = usize::try_from(raw_stride)
            .ok()
            .filter(|&s| s >= min_4bpp_stride as usize)
            .unwrap_or(min_4bpp_stride as usize);

        let required = src_stride.checked_mul(height as usize)?;
        if src.len() >= required {
            let mut dst = mailbox.take_scratch(required);
            dst.copy_from_slice(&src[..required]);
            return Some(VideoFrame {
                width,
                height,
                stride_bytes: src_stride as u32,
                format: fmt,
                timestamp_ns,
                data: dst,
            });
        }
        return None;
    }

    // 24-bit fallback (RGB or BGR) packed into 32-bit RGBA/BGRA for GPU upload.
    let (target_fmt, is_3bpp) = match pw_format {
        VideoFormat::RGB => (PixelFormat::Rgba8, true),
        VideoFormat::BGR => (PixelFormat::Bgra8, true),
        _ => (PixelFormat::Rgba8, false),
    };
    if !is_3bpp {
        return None;
    }

    let min_3bpp_stride = (width as usize).checked_mul(3)?;
    let src_stride = usize::try_from(raw_stride)
        .ok()
        .filter(|&s| s >= min_3bpp_stride)
        .unwrap_or(min_3bpp_stride);
    let required_src = src_stride.checked_mul(height as usize)?;
    if src.len() < required_src {
        return None;
    }

    let dst_len = (min_4bpp_stride as usize).checked_mul(height as usize)?;
    let mut dst = mailbox.take_scratch(dst_len);
    for row in 0..height as usize {
        let src_row = &src[row * src_stride..row * src_stride + min_3bpp_stride];
        let dst_row =
            &mut dst[row * min_4bpp_stride as usize..(row + 1) * min_4bpp_stride as usize];
        for (px_in, px_out) in src_row
            .as_chunks::<3>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
        {
            px_out[0] = px_in[0];
            px_out[1] = px_in[1];
            px_out[2] = px_in[2];
            px_out[3] = 255;
        }
    }

    Some(VideoFrame {
        width,
        height,
        stride_bytes: min_4bpp_stride,
        format: target_fmt,
        timestamp_ns,
        data: dst,
    })
}
