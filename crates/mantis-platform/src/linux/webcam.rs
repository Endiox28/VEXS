//! Linux V4L2 webcam capture via `nokhwa` with MJPEG priority for high-FPS USB capture.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nokhwa::Camera;
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
    Resolution,
};
use tracing::{info, warn};

use crate::error::{PlatformError, Result};
use crate::video::{
    AtomicCaptureStats, CaptureState, CaptureStats, LatestFrameMailbox, PixelFormat,
    VideoCaptureSource, VideoDeviceInfo, VideoFrame, WebcamCaptureConfig,
};

/// Queries local Video4Linux camera devices.
pub fn enumerate_webcams() -> Result<Vec<VideoDeviceInfo>> {
    let cameras = nokhwa::query(ApiBackend::Video4Linux)
        .map_err(|err| PlatformError::Webcam(err.to_string()))?;

    let mut devices = Vec::with_capacity(cameras.len());
    for info in cameras {
        let index = match info.index() {
            CameraIndex::Index(idx) => *idx,
            CameraIndex::String(s) => s.parse::<u32>().unwrap_or(devices.len() as u32),
        };
        devices.push(VideoDeviceInfo {
            index,
            name: info.human_name(),
            description: info.description().to_owned(),
        });
    }
    Ok(devices)
}

/// Linux V4L2 webcam capture running on a dedicated background thread.
pub struct LinuxWebcamCapture {
    config: WebcamCaptureConfig,
    label: String,
    mailbox: LatestFrameMailbox,
    state: Arc<Mutex<CaptureState>>,
    stats: Arc<AtomicCaptureStats>,
    stop_requested: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LinuxWebcamCapture {
    /// Creates an unstarted webcam capture instance.
    #[must_use]
    pub fn new(config: WebcamCaptureConfig) -> Self {
        let label = format!("Webcam #{}", config.device_index);
        Self {
            config,
            label,
            mailbox: LatestFrameMailbox::new(),
            state: Arc::new(Mutex::new(CaptureState::Stopped)),
            stats: Arc::new(AtomicCaptureStats::default()),
            stop_requested: Arc::new(AtomicBool::new(false)),
            worker: None,
        }
    }
}

impl VideoCaptureSource for LinuxWebcamCapture {
    fn start(&mut self) -> Result<()> {
        self.stop();
        self.stop_requested.store(false, Ordering::SeqCst);
        self.stats.set_fps(0.0);
        set_state(&self.state, CaptureState::Starting);

        let config = self.config.clone();
        let mailbox = self.mailbox.clone();
        let state = Arc::clone(&self.state);
        let stats = Arc::clone(&self.stats);
        let stop_requested = Arc::clone(&self.stop_requested);

        let handle = std::thread::Builder::new()
            .name(format!("mantis-webcam-{}", config.device_index))
            .spawn(move || {
                if let Err(err) =
                    run_webcam_worker(&config, &mailbox, &state, &stats, &stop_requested)
                {
                    warn!(error = %err, "webcam worker stopped with error");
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

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for LinuxWebcamCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set_state(slot: &Arc<Mutex<CaptureState>>, next: CaptureState) {
    if let Ok(mut guard) = slot.lock() {
        *guard = next;
    }
}

/// Picks the closest `(Resolution, fps)` entry from a V4L2 capability map for `frame_format`.
pub(crate) fn pick_best_format_from_map(
    formats: &HashMap<Resolution, Vec<u32>>,
    frame_format: FrameFormat,
    preferred_width: u32,
    preferred_height: u32,
    preferred_fps: u32,
) -> Option<CameraFormat> {
    let mut best_res: Option<Resolution> = None;
    let mut best_res_dist = i64::MAX;
    let mut best_res_area = 0i64;
    let mut best_fps_list: Option<&Vec<u32>> = None;

    for (res, fps_list) in formats {
        if fps_list.is_empty() {
            continue;
        }
        let dx = i64::from(res.width()) - i64::from(preferred_width);
        let dy = i64::from(res.height()) - i64::from(preferred_height);
        let dist = dx * dx + dy * dy;
        let area = i64::from(res.width()) * i64::from(res.height());

        if dist < best_res_dist || (dist == best_res_dist && area > best_res_area) {
            best_res_dist = dist;
            best_res_area = area;
            best_res = Some(*res);
            best_fps_list = Some(fps_list);
        }
    }

    let res = best_res?;
    let fps_list = best_fps_list?;
    let best_fps = fps_list
        .iter()
        .copied()
        .min_by_key(|&fps| (fps.abs_diff(preferred_fps), std::cmp::Reverse(fps)))?;

    Some(CameraFormat::new(res, frame_format, best_fps))
}

fn try_configure_format(
    camera: &mut Camera,
    frame_format: FrameFormat,
    config: &WebcamCaptureConfig,
) -> bool {
    let Ok(map) = camera.compatible_list_by_resolution(frame_format) else {
        return false;
    };
    let Some(chosen) = pick_best_format_from_map(
        &map,
        frame_format,
        config.preferred_width,
        config.preferred_height,
        config.preferred_fps,
    ) else {
        return false;
    };

    let req = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::Exact(chosen));
    if let Err(err) = camera.set_camera_requset(req) {
        warn!(?chosen, error = %err, "camera rejected candidate format");
        return false;
    }

    camera.camera_format().format() == frame_format
}

fn open_camera(config: &WebcamCaptureConfig) -> Result<Camera> {
    let idx = CameraIndex::Index(config.device_index);
    let probe_req = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::None);
    let mut camera = Camera::with_backend(idx, probe_req, ApiBackend::Video4Linux)
        .map_err(|err| PlatformError::Webcam(err.to_string()))?;

    // Strictly prioritize MJPEG to avoid USB 2.0 bandwidth throttling (5-10 FPS on YUYV 1080p).
    if try_configure_format(&mut camera, FrameFormat::MJPEG, config) {
        return Ok(camera);
    }

    warn!(
        device_index = config.device_index,
        "MJPEG unsupported or rejected; falling back to YUYV"
    );
    if try_configure_format(&mut camera, FrameFormat::YUYV, config) {
        return Ok(camera);
    }

    // Last resort: use whatever compatible format nokhwa exposes at highest framerate.
    if let Ok(all) = camera.compatible_camera_formats()
        && let Some(best_fallback) = all
            .into_iter()
            .max_by_key(|fmt| (fmt.frame_rate(), fmt.width() * fmt.height()))
    {
        let req = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::Exact(best_fallback));
        let _ = camera.set_camera_requset(req);
    }

    Ok(camera)
}

fn run_webcam_worker(
    config: &WebcamCaptureConfig,
    mailbox: &LatestFrameMailbox,
    state: &Arc<Mutex<CaptureState>>,
    stats: &Arc<AtomicCaptureStats>,
    stop_requested: &Arc<AtomicBool>,
) -> Result<()> {
    let mut camera = open_camera(config)?;
    camera
        .open_stream()
        .map_err(|err| PlatformError::Webcam(err.to_string()))?;

    let fmt = camera.camera_format();
    let fmt_label = fmt.format().to_string();
    stats.set_stream_format(fmt.width(), fmt.height(), fmt_label.clone());
    info!(
        device_index = config.device_index,
        width = fmt.width(),
        height = fmt.height(),
        fps = fmt.frame_rate(),
        fourcc = %fmt_label,
        "V4L2 webcam stream opened"
    );
    set_state(state, CaptureState::Active);

    let start_instant = Instant::now();
    let mut fps_window_start = Instant::now();
    let mut fps_window_frames = 0u32;
    let mut consecutive_errors = 0u32;

    while !stop_requested.load(Ordering::Relaxed) {
        match camera.frame() {
            Ok(buffer) => {
                consecutive_errors = 0;
                let res = buffer.resolution();
                let width = res.width_x;
                let height = res.height_y;
                if width == 0 || height == 0 {
                    continue;
                }

                // Decode MJPEG/YUYV -> RGBA on this dedicated worker thread (never on the UI thread).
                let byte_len = (width as usize)
                    .saturating_mul(height as usize)
                    .saturating_mul(4);
                let mut rgba_buf = mailbox.take_scratch(byte_len);
                if let Err(err) = buffer.decode_image_to_buffer::<RgbAFormat>(&mut rgba_buf) {
                    warn!(error = %err, "failed to decode webcam frame");
                    mailbox.recycle(rgba_buf);
                    continue;
                }

                let timestamp_ns = start_instant.elapsed().as_nanos() as u64;
                mailbox.publish(VideoFrame {
                    width,
                    height,
                    stride_bytes: width * 4,
                    format: PixelFormat::Rgba8,
                    timestamp_ns,
                    data: rgba_buf,
                });

                fps_window_frames += 1;
                let elapsed = fps_window_start.elapsed();
                if elapsed >= Duration::from_millis(500) {
                    let measured = fps_window_frames as f32 / elapsed.as_secs_f32();
                    stats.set_fps(measured);
                    fps_window_frames = 0;
                    fps_window_start = Instant::now();
                }
            }
            Err(err) => {
                consecutive_errors += 1;
                if consecutive_errors >= 15 {
                    let _ = camera.stop_stream();
                    return Err(PlatformError::Webcam(format!(
                        "capture interrompue après erreurs répétées : {err}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    let _ = camera.stop_stream();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::pick_best_format_from_map;
    use nokhwa::utils::{FrameFormat, Resolution};
    use std::collections::HashMap;

    #[test]
    fn prefers_exact_resolution_and_closest_fps() {
        let mut map = HashMap::new();
        map.insert(Resolution::new(640, 480), vec![15, 30, 60]);
        map.insert(Resolution::new(1280, 720), vec![30, 60]);
        map.insert(Resolution::new(1920, 1080), vec![15, 30]);

        let picked_1080 = pick_best_format_from_map(&map, FrameFormat::MJPEG, 1920, 1080, 30);
        assert!(picked_1080.is_some());
        if let Some(fmt) = picked_1080 {
            assert_eq!(fmt.width(), 1920);
            assert_eq!(fmt.height(), 1080);
            assert_eq!(fmt.frame_rate(), 30);
            assert_eq!(fmt.format(), FrameFormat::MJPEG);
        }

        let picked_720 = pick_best_format_from_map(&map, FrameFormat::MJPEG, 1280, 720, 60);
        assert!(picked_720.is_some());
        if let Some(fmt) = picked_720 {
            assert_eq!(fmt.width(), 1280);
            assert_eq!(fmt.height(), 720);
            assert_eq!(fmt.frame_rate(), 60);
        }
    }
}
