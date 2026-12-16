//! Unified single-encode output session driving local Recording, RTMP/SRT Streaming, and RAM Replay Buffer simultaneously.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::sample::{Sample, Type as SampleType};
use ffmpeg_next::software::scaling::Context as SwsContext;
use ffmpeg_next::{ChannelLayout, Dictionary, Packet, Rational, codec, encoder, format, frame};
use tracing::{info, warn};
use vexs_audio::{SAMPLE_RATE_HZ, STEREO_CHANNELS};
use vexs_core::{ChapterMarker, StreamProtocol, VideoEncoderPreference};
use vexs_platform::{AudioRingConsumer, drain_ring_samples};

use crate::error::{EncoderError, Result};
use crate::probe::{ActiveVideoEncoder, candidate_order, ensure_ffmpeg_init};
use crate::recorder::{EncodedVideoFormat, EncodedVideoInput, populate_yuv_video_frame};
use crate::replay::{BufferedPacket, ReplayPacketBuffer};
use crate::stream::{build_stream_target, redacted_server_label};

const VIDEO_TIME_BASE: Rational = Rational(1, 90_000);
const AUDIO_TIME_BASE: Rational = Rational(1, SAMPLE_RATE_HZ as i32);

/// Configuration for the shared H.264 + AAC encoding session.
#[derive(Debug, Clone)]
pub struct OutputSessionConfig {
    /// Video width in pixels (rounded down to even).
    pub width: u32,
    /// Video height in pixels (rounded down to even).
    pub height: u32,
    /// Frame rate numerator.
    pub fps_num: u32,
    /// Frame rate denominator.
    pub fps_den: u32,
    /// Target H.264 bitrate in kbps.
    pub video_bitrate_kbps: u32,
    /// Target AAC bitrate in kbps.
    pub audio_bitrate_kbps: u32,
    /// Preferred H.264 encoder backend.
    pub encoder_preference: VideoEncoderPreference,
}

/// Lock-free telemetry snapshot exposed to the UI status bar and Controls panel.
#[derive(Debug, Clone, Default)]
pub struct SessionTelemetry {
    /// Active H.264 encoder backend.
    pub active_encoder: Option<ActiveVideoEncoder>,
    /// Measured encoding frame rate.
    pub encoded_fps: f32,
    /// Video frames dropped due to encoder queue saturation.
    pub dropped_frames: u64,
    /// True while local file recording is active.
    pub record_active: bool,
    /// Elapsed recording duration.
    pub record_elapsed: Duration,
    /// Number of chapter markers embedded in the current recording.
    pub chapter_count: u32,
    /// Last non-fatal recording error.
    pub record_error: Option<String>,
    /// True while live RTMP/RTMPS/SRT streaming is active.
    pub stream_active: bool,
    /// Elapsed streaming duration.
    pub stream_elapsed: Duration,
    /// Current measured network upload bitrate in kbps.
    pub stream_kbps: u32,
    /// Last non-fatal streaming error.
    pub stream_error: Option<String>,
    /// True while the RAM Replay Buffer is capturing.
    pub replay_active: bool,
    /// Current RAM footprint of cached replay packets in bytes.
    pub replay_ram_bytes: u64,
    /// Current cached replay duration in seconds.
    pub replay_cached_secs: f32,
}

#[derive(Debug, Default)]
struct AtomicTelemetry {
    encoded_fps_tenths: AtomicU32,
    dropped_frames: AtomicU64,
    record_active: AtomicBool,
    record_elapsed_ms: AtomicU64,
    chapter_count: AtomicU32,
    record_error: Mutex<Option<String>>,
    stream_active: AtomicBool,
    stream_elapsed_ms: AtomicU64,
    stream_kbps: AtomicU32,
    stream_error: Mutex<Option<String>>,
    replay_active: AtomicBool,
    replay_ram_bytes: AtomicU64,
    replay_cached_tenths: AtomicU32,
}

impl AtomicTelemetry {
    fn snapshot(&self, active_encoder: ActiveVideoEncoder) -> SessionTelemetry {
        SessionTelemetry {
            active_encoder: Some(active_encoder),
            encoded_fps: self.encoded_fps_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            dropped_frames: self.dropped_frames.load(Ordering::Relaxed),
            record_active: self.record_active.load(Ordering::Relaxed),
            record_elapsed: Duration::from_millis(self.record_elapsed_ms.load(Ordering::Relaxed)),
            chapter_count: self.chapter_count.load(Ordering::Relaxed),
            record_error: self.record_error.lock().ok().and_then(|g| g.clone()),
            stream_active: self.stream_active.load(Ordering::Relaxed),
            stream_elapsed: Duration::from_millis(self.stream_elapsed_ms.load(Ordering::Relaxed)),
            stream_kbps: self.stream_kbps.load(Ordering::Relaxed),
            stream_error: self.stream_error.lock().ok().and_then(|g| g.clone()),
            replay_active: self.replay_active.load(Ordering::Relaxed),
            replay_ram_bytes: self.replay_ram_bytes.load(Ordering::Relaxed),
            replay_cached_secs: self.replay_cached_tenths.load(Ordering::Relaxed) as f32 / 10.0,
        }
    }
}

enum SessionCommand {
    StartRecording {
        output_path: PathBuf,
        audio_bitrate_kbps: u32,
        extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
        reply: mpsc::SyncSender<Result<()>>,
    },
    StopRecording {
        reply: mpsc::SyncSender<Result<PathBuf>>,
    },
    StartStreaming {
        protocol: StreamProtocol,
        server_url: String,
        stream_key: String,
        reply: mpsc::SyncSender<Result<()>>,
    },
    StopStreaming {
        reply: mpsc::SyncSender<Result<()>>,
    },
    SetReplayBuffer {
        enabled: bool,
        duration_secs: u32,
    },
    SaveReplay {
        output_path: PathBuf,
        reply: mpsc::SyncSender<Result<PathBuf>>,
    },
    AddChapter {
        title: String,
        reply: mpsc::SyncSender<Result<ChapterMarker>>,
    },
    Shutdown,
}

/// Cloneable lock-free video submission & buffer-recycling bridge for the decoupled render thread.
#[derive(Clone)]
pub struct OutputVideoSink {
    video_tx: mpsc::SyncSender<EncodedVideoInput>,
    recycle_rx: Arc<Mutex<mpsc::Receiver<Vec<u8>>>>,
    active_encoder: ActiveVideoEncoder,
    telemetry: Arc<AtomicTelemetry>,
}

impl OutputVideoSink {
    /// Returns the preferred GPU-converted pixel format for the active encoder backend.
    #[must_use]
    pub const fn preferred_format(&self) -> EncodedVideoFormat {
        match self.active_encoder {
            ActiveVideoEncoder::Nvenc
            | ActiveVideoEncoder::HevcNvenc
            | ActiveVideoEncoder::MediaFoundation
            | ActiveVideoEncoder::Vaapi => EncodedVideoFormat::Nv12,
            ActiveVideoEncoder::SoftwareX264 => EncodedVideoFormat::Yuv420p,
        }
    }

    /// Submits a frame without blocking; drops on back-pressure without stalling the render clock.
    #[must_use]
    pub fn try_push_video_frame(&self, frame: EncodedVideoInput) -> bool {
        if self.video_tx.try_send(frame).is_ok() {
            true
        } else {
            self.telemetry
                .dropped_frames
                .fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Returns a consumed frame buffer back to the GPU readback staging pool for reuse.
    #[must_use]
    pub fn try_recv_recycled_buffer(&self) -> Option<Vec<u8>> {
        self.recycle_rx.try_lock().ok()?.try_recv().ok()
    }
}

/// Shared single-encode session supporting simultaneous Recording, Streaming, and Replay Buffer.
pub struct OutputSession {
    video_tx: Option<mpsc::SyncSender<EncodedVideoInput>>,
    recycle_rx: Arc<Mutex<mpsc::Receiver<Vec<u8>>>>,
    cmd_tx: Option<mpsc::Sender<SessionCommand>>,
    stop_flag: Arc<AtomicBool>,
    active_encoder: ActiveVideoEncoder,
    telemetry: Arc<AtomicTelemetry>,
    worker: Option<JoinHandle<()>>,
}

impl OutputSession {
    /// Starts the shared H.264 + AAC encoding pipeline.
    pub fn start(config: OutputSessionConfig, audio_mix_cons: AudioRingConsumer) -> Result<Self> {
        ensure_ffmpeg_init()?;

        let even_w = config.width & !1;
        let even_h = config.height & !1;
        if even_w < 2 || even_h < 2 || config.fps_num == 0 || config.fps_den == 0 {
            return Err(EncoderError::InvalidConfig(format!(
                "invalid output geometry/fps: {}x{} @ {}/{}",
                config.width, config.height, config.fps_num, config.fps_den
            )));
        }

        let mut norm = config;
        norm.width = even_w;
        norm.height = even_h;

        let (video_tx, video_rx) = mpsc::sync_channel::<EncodedVideoInput>(4);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(8);
        let (cmd_tx, cmd_rx) = mpsc::channel::<SessionCommand>();
        let (startup_tx, startup_rx) = mpsc::sync_channel::<Result<ActiveVideoEncoder>>(1);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let telemetry = Arc::new(AtomicTelemetry::default());

        let w_stop = Arc::clone(&stop_flag);
        let w_tel = Arc::clone(&telemetry);

        let worker = std::thread::Builder::new()
            .name("vexs-output-session".to_owned())
            .spawn(move || {
                run_session_worker(
                    norm,
                    video_rx,
                    recycle_tx,
                    cmd_rx,
                    audio_mix_cons,
                    startup_tx,
                    w_stop,
                    w_tel,
                );
            })
            .map_err(|source| EncoderError::Io {
                path: PathBuf::from("output_session"),
                source,
            })?;

        let active_encoder = match startup_rx.recv() {
            Ok(Ok(enc)) => enc,
            Ok(Err(err)) => {
                let _ = worker.join();
                return Err(err);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(EncoderError::WorkerStopped);
            }
        };

        Ok(Self {
            video_tx: Some(video_tx),
            recycle_rx: Arc::new(Mutex::new(recycle_rx)),
            cmd_tx: Some(cmd_tx),
            stop_flag,
            active_encoder,
            telemetry,
            worker: Some(worker),
        })
    }

    /// Returns a cloneable video submission + buffer recycling bridge for the render thread.
    #[must_use]
    pub fn video_sink(&self) -> Option<OutputVideoSink> {
        let tx = self.video_tx.as_ref()?.clone();
        Some(OutputVideoSink {
            video_tx: tx,
            recycle_rx: Arc::clone(&self.recycle_rx),
            active_encoder: self.active_encoder,
            telemetry: Arc::clone(&self.telemetry),
        })
    }

    /// Non-blocking video frame submission; returns `false` if dropped due to back-pressure.
    #[must_use]
    pub fn try_push_video_frame(&self, frame: EncodedVideoInput) -> bool {
        let Some(tx) = &self.video_tx else {
            return false;
        };
        if tx.try_send(frame).is_ok() {
            true
        } else {
            self.telemetry
                .dropped_frames
                .fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Returns lock-free live telemetry for UI panels and status bar.
    #[must_use]
    pub fn telemetry(&self) -> SessionTelemetry {
        self.telemetry.snapshot(self.active_encoder)
    }

    /// Returns the active H.264 encoder backend.
    #[must_use]
    pub const fn active_encoder(&self) -> ActiveVideoEncoder {
        self.active_encoder
    }

    /// Starts local file recording using the already-running shared H.264/AAC encoders.
    pub fn start_recording(
        &self,
        output_path: PathBuf,
        audio_bitrate_kbps: u32,
        extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
    ) -> Result<()> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::StartRecording {
                output_path,
                audio_bitrate_kbps,
                extra_audio_tracks,
                reply,
            })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Stops local file recording and finalizes the container without interrupting streaming/replay.
    pub fn stop_recording(&self) -> Result<PathBuf> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::StopRecording { reply })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Connects and starts live RTMP, RTMPS, or SRT streaming from the shared encoded stream.
    pub fn start_streaming(
        &self,
        protocol: StreamProtocol,
        server_url: String,
        stream_key: String,
    ) -> Result<()> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::StartStreaming {
                protocol,
                server_url,
                stream_key,
                reply,
            })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Stops live streaming cleanly without interrupting recording or replay buffer.
    pub fn stop_streaming(&self) -> Result<()> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::StopStreaming { reply })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Enables or updates the RAM Replay Buffer rolling duration (`15..=300` s).
    pub fn set_replay_buffer(&self, enabled: bool, duration_secs: u32) -> Result<()> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        cmd_tx
            .send(SessionCommand::SetReplayBuffer {
                enabled,
                duration_secs,
            })
            .map_err(|_| EncoderError::WorkerStopped)
    }

    /// Triggers an instant non-blocking save of the current Replay Buffer to `output_path`.
    pub fn save_replay(&self, output_path: PathBuf) -> Result<PathBuf> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::SaveReplay { output_path, reply })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Inserts a timestamped chapter marker into the currently active recording.
    pub fn add_chapter_marker(&self, title: impl Into<String>) -> Result<ChapterMarker> {
        let Some(cmd_tx) = &self.cmd_tx else {
            return Err(EncoderError::WorkerStopped);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        cmd_tx
            .send(SessionCommand::AddChapter {
                title: title.into(),
                reply,
            })
            .map_err(|_| EncoderError::WorkerStopped)?;
        rx.recv().map_err(|_| EncoderError::WorkerStopped)?
    }

    /// Shuts down the shared encoding session and flushes all active outputs.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(cmd_tx) = self.cmd_tx.take() {
            let _ = cmd_tx.send(SessionCommand::Shutdown);
        }
        let _ = self.video_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for OutputSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SharedEncoders {
    active_encoder: ActiveVideoEncoder,
    video_encoder: encoder::Video,
    video_params: codec::Parameters,
    video_pix_fmt: ffmpeg::format::Pixel,
    audio_encoder: encoder::Audio,
    audio_params: codec::Parameters,
    audio_frame_samples: usize,
    audio_mix_cons: AudioRingConsumer,
    audio_pcm_accum: Vec<f32>,
    audio_samples_written: i64,
}

struct ExtraIsoAudioTrack {
    stream_index: usize,
    encoder: encoder::Audio,
    consumer: AudioRingConsumer,
    pcm_accum: Vec<f32>,
    frame_samples: usize,
    samples_written: i64,
    ost_time_base: Rational,
}

struct MuxerSink {
    octx: format::context::Output,
    output_path: PathBuf,
    video_stream_index: usize,
    audio_stream_index: usize,
    video_ost_tb: Rational,
    audio_ost_tb: Rational,
    base_video_raw_pts: Option<i64>,
    base_audio_samples: i64,
    last_video_dts: i64,
    last_audio_dts: i64,
    started_at: Instant,
    bytes_win_start: Instant,
    bytes_win_accum: u64,
    extra_audio: Vec<ExtraIsoAudioTrack>,
    chapters: Vec<ChapterMarker>,
}

impl MuxerSink {
    fn open_file(
        output_path: PathBuf,
        video_params: &codec::Parameters,
        audio_params: &codec::Parameters,
        audio_bitrate_kbps: u32,
        extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
    ) -> Result<Self> {
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| EncoderError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut octx = format::output(&output_path)?;
        let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);

        let mut v_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let video_stream_index = v_ost.index();
        v_ost.set_parameters(video_params.clone());
        v_ost.set_time_base(VIDEO_TIME_BASE);

        let mut a_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let audio_stream_index = a_ost.index();
        a_ost.set_parameters(audio_params.clone());
        a_ost.set_time_base(AUDIO_TIME_BASE);

        let mut extra_audio = Vec::with_capacity(extra_audio_tracks.len());
        if !extra_audio_tracks.is_empty() {
            let aac_codec = encoder::find_by_name("aac")
                .or_else(|| encoder::find(codec::Id::AAC))
                .ok_or_else(|| EncoderError::NoAudioEncoder("AAC codec not found".to_owned()))?;
            for (title, consumer) in extra_audio_tracks {
                let mut ost = octx.add_stream(aac_codec)?;
                let idx = ost.index();
                let mut enc = codec::context::Context::new_with_codec(aac_codec)
                    .encoder()
                    .audio()?;
                enc.set_rate(SAMPLE_RATE_HZ as i32);
                enc.set_channel_layout(ChannelLayout::STEREO);
                enc.set_format(Sample::F32(SampleType::Planar));
                enc.set_bit_rate((audio_bitrate_kbps as usize).saturating_mul(1000));
                enc.set_time_base(AUDIO_TIME_BASE);
                if global_header {
                    enc.set_flags(codec::Flags::GLOBAL_HEADER);
                }
                let opened = enc.open_as(aac_codec)?;
                let frame_samples = (opened.frame_size() as usize).max(1024);
                ost.set_parameters(&opened);
                ost.set_time_base(AUDIO_TIME_BASE);
                let mut meta = Dictionary::new();
                meta.set("title", &title);
                ost.set_metadata(meta);
                extra_audio.push(ExtraIsoAudioTrack {
                    stream_index: idx,
                    encoder: opened,
                    consumer,
                    pcm_accum: Vec::with_capacity(frame_samples * STEREO_CHANNELS * 4),
                    frame_samples,
                    samples_written: 0,
                    ost_time_base: AUDIO_TIME_BASE,
                });
            }
        }

        octx.write_header()?;
        let video_ost_tb = octx
            .stream(video_stream_index)
            .map_or(VIDEO_TIME_BASE, |s| s.time_base());
        let audio_ost_tb = octx
            .stream(audio_stream_index)
            .map_or(AUDIO_TIME_BASE, |s| s.time_base());
        for track in &mut extra_audio {
            track.ost_time_base = octx
                .stream(track.stream_index)
                .map_or(AUDIO_TIME_BASE, |s| s.time_base());
        }

        let now = Instant::now();
        Ok(Self {
            octx,
            output_path,
            video_stream_index,
            audio_stream_index,
            video_ost_tb,
            audio_ost_tb,
            base_video_raw_pts: None,
            base_audio_samples: 0,
            last_video_dts: -1,
            last_audio_dts: -1,
            started_at: now,
            bytes_win_start: now,
            bytes_win_accum: 0,
            extra_audio,
            chapters: Vec::new(),
        })
    }

    fn open_stream(
        protocol: StreamProtocol,
        server_url: &str,
        stream_key: &str,
        video_params: &codec::Parameters,
        audio_params: &codec::Parameters,
    ) -> Result<Self> {
        let (full_url, muxer_fmt) = build_stream_target(protocol, server_url, stream_key)?;
        let safe_label = redacted_server_label(server_url);

        let mut opts = Dictionary::new();
        if matches!(protocol, StreamProtocol::Rtmp | StreamProtocol::Rtmps) {
            opts.set("flvflags", "no_duration_filesize");
        }

        let mut octx = format::output_as_with(&full_url, muxer_fmt, opts).map_err(|err| {
            EncoderError::StreamConnect(format!("échec connexion vers {safe_label} : {err}"))
        })?;

        let mut v_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let video_stream_index = v_ost.index();
        v_ost.set_parameters(video_params.clone());
        v_ost.set_time_base(VIDEO_TIME_BASE);

        let mut a_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let audio_stream_index = a_ost.index();
        a_ost.set_parameters(audio_params.clone());
        a_ost.set_time_base(AUDIO_TIME_BASE);

        octx.write_header().map_err(|err| {
            EncoderError::StreamConnect(format!(
                "échec handshake {muxer_fmt} ({safe_label}) : {err}"
            ))
        })?;

        let video_ost_tb = octx
            .stream(video_stream_index)
            .map_or(VIDEO_TIME_BASE, |s| s.time_base());
        let audio_ost_tb = octx
            .stream(audio_stream_index)
            .map_or(AUDIO_TIME_BASE, |s| s.time_base());

        info!(protocol = %protocol.display_name(), target = %safe_label, "live stream connected");
        let now = Instant::now();
        Ok(Self {
            octx,
            output_path: PathBuf::from(safe_label),
            video_stream_index,
            audio_stream_index,
            video_ost_tb,
            audio_ost_tb,
            base_video_raw_pts: None,
            base_audio_samples: 0,
            last_video_dts: -1,
            last_audio_dts: -1,
            started_at: now,
            bytes_win_start: now,
            bytes_win_accum: 0,
            extra_audio: Vec::new(),
            chapters: Vec::new(),
        })
    }

    fn write_video_packet(&mut self, pkt: &BufferedPacket) -> Result<()> {
        if self.base_video_raw_pts.is_none() {
            if !pkt.is_key {
                return Ok(());
            }
            self.base_video_raw_pts = Some(pkt.raw_pts);
            self.base_audio_samples =
                (i128::from(pkt.pts_90k) * i128::from(SAMPLE_RATE_HZ) / 90_000) as i64;
        }

        let Some(base) = self.base_video_raw_pts else {
            return Ok(());
        };
        let mut cloned = pkt.packet.clone();
        let rel_pts = (pkt.raw_pts - base).max(0);
        let mut rel_dts = (pkt.raw_dts - base).max(0);
        if rel_dts <= self.last_video_dts {
            rel_dts = self.last_video_dts + 1;
        }
        self.last_video_dts = rel_dts;
        let adj_pts = rel_pts.max(rel_dts);

        cloned.set_pts(Some(adj_pts));
        cloned.set_dts(Some(rel_dts));
        cloned.set_position(-1);
        cloned.set_stream(self.video_stream_index);
        cloned.rescale_ts(VIDEO_TIME_BASE, self.video_ost_tb);
        self.bytes_win_accum = self.bytes_win_accum.saturating_add(pkt.byte_len as u64);
        cloned.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    fn write_audio_packet(&mut self, pkt: &BufferedPacket) -> Result<()> {
        if self.base_video_raw_pts.is_none() {
            return Ok(());
        }
        if pkt.raw_pts < self.base_audio_samples {
            return Ok(());
        }

        let mut cloned = pkt.packet.clone();
        let rel_pts = (pkt.raw_pts - self.base_audio_samples).max(0);
        let mut rel_dts = (pkt.raw_dts - self.base_audio_samples).max(0);
        if rel_dts <= self.last_audio_dts {
            rel_dts = self.last_audio_dts + 1;
        }
        self.last_audio_dts = rel_dts;
        let adj_pts = rel_pts.max(rel_dts);

        cloned.set_pts(Some(adj_pts));
        cloned.set_dts(Some(rel_dts));
        cloned.set_position(-1);
        cloned.set_stream(self.audio_stream_index);
        cloned.rescale_ts(AUDIO_TIME_BASE, self.audio_ost_tb);
        self.bytes_win_accum = self.bytes_win_accum.saturating_add(pkt.byte_len as u64);
        cloned.write_interleaved(&mut self.octx)?;
        Ok(())
    }

    fn drain_extra_audio(&mut self, scratch: &mut [f32; 4096], flush_tail: bool) -> Result<()> {
        for track in &mut self.extra_audio {
            loop {
                let n = drain_ring_samples(&mut track.consumer, scratch);
                if n == 0 {
                    break;
                }
                if self.base_video_raw_pts.is_some() {
                    track.pcm_accum.extend_from_slice(&scratch[..n]);
                }
            }

            let needed = track.frame_samples * STEREO_CHANNELS;
            while track.pcm_accum.len() >= needed {
                write_aac_frame(
                    &mut track.encoder,
                    &mut self.octx,
                    track.stream_index,
                    track.ost_time_base,
                    track.frame_samples,
                    &track.pcm_accum[..needed],
                    track.samples_written,
                )?;
                track.pcm_accum.drain(..needed);
                track.samples_written += track.frame_samples as i64;
            }

            if flush_tail && !track.pcm_accum.is_empty() {
                track.pcm_accum.resize(needed, 0.0);
                write_aac_frame(
                    &mut track.encoder,
                    &mut self.octx,
                    track.stream_index,
                    track.ost_time_base,
                    track.frame_samples,
                    &track.pcm_accum[..needed],
                    track.samples_written,
                )?;
                track.pcm_accum.clear();
                track.samples_written += track.frame_samples as i64;
            }
        }
        Ok(())
    }

    fn close(mut self) -> Result<PathBuf> {
        let mut scratch = [0.0_f32; 4096];
        let _ = self.drain_extra_audio(&mut scratch, true);
        let mut pkt = Packet::empty();
        for track in &mut self.extra_audio {
            let _ = track.encoder.send_eof();
            while track.encoder.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(track.stream_index);
                pkt.rescale_ts(AUDIO_TIME_BASE, track.ost_time_base);
                let _ = pkt.write_interleaved(&mut self.octx);
            }
        }
        let total_ms = (self.started_at.elapsed().as_millis() as i64).max(1);
        for (idx, ch) in self.chapters.iter().enumerate() {
            let start_i64 = ch.start_ms as i64;
            let end_i64 = self
                .chapters
                .get(idx + 1)
                .map_or(total_ms, |next| next.start_ms as i64)
                .max(start_i64 + 1);
            let _ = self
                .octx
                .add_chapter(ch.id, Rational(1, 1000), start_i64, end_i64, &ch.title);
        }
        self.octx.write_trailer()?;
        Ok(self.output_path)
    }
}

fn open_shared_encoders(
    config: &OutputSessionConfig,
    audio_mix_cons: AudioRingConsumer,
) -> Result<SharedEncoders> {
    let mut last_err = String::new();
    let fps_int = (config.fps_num / config.fps_den.max(1)).clamp(15, 60);

    for candidate in candidate_order(config.encoder_preference) {
        let codec_name = candidate.ffmpeg_name();
        let Some(codec) = encoder::find_by_name(codec_name) else {
            last_err.push_str(&format!("{codec_name}: introuvable; "));
            continue;
        };

        let mut video_enc = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        let pix_fmt = candidate.pixel_format();
        video_enc.set_width(config.width);
        video_enc.set_height(config.height);
        video_enc.set_format(pix_fmt);
        video_enc.set_time_base(VIDEO_TIME_BASE);
        video_enc.set_frame_rate(Some(Rational(config.fps_num as i32, config.fps_den as i32)));
        video_enc.set_bit_rate((config.video_bitrate_kbps as usize).saturating_mul(1000));
        // 1-second GOP guarantees fast IDR keyframes for Replay Buffer & Streaming join.
        video_enc.set_gop(fps_int);
        video_enc.set_max_b_frames(0);
        video_enc.set_flags(codec::Flags::GLOBAL_HEADER);

        let mut opts = Dictionary::new();
        match candidate {
            ActiveVideoEncoder::SoftwareX264 => {
                opts.set("preset", "veryfast");
                opts.set("tune", "zerolatency");
            }
            ActiveVideoEncoder::Nvenc | ActiveVideoEncoder::HevcNvenc => {
                opts.set("preset", "p4");
                opts.set("tune", "ll");
            }
            ActiveVideoEncoder::Vaapi => {
                opts.set("rc_mode", "CBR");
            }
            ActiveVideoEncoder::MediaFoundation => {}
        }

        let opened_video = match video_enc.open_as_with(codec, opts) {
            Ok(opened) => opened,
            Err(err) => {
                warn!(encoder = codec_name, error = %err, "shared video encoder rejected candidate");
                last_err.push_str(&format!("{codec_name}: {err}; "));
                continue;
            }
        };

        let aac_codec = encoder::find_by_name("aac")
            .or_else(|| encoder::find(codec::Id::AAC))
            .ok_or_else(|| EncoderError::NoAudioEncoder("AAC codec not found".to_owned()))?;
        let mut audio_enc = codec::context::Context::new_with_codec(aac_codec)
            .encoder()
            .audio()?;
        audio_enc.set_rate(SAMPLE_RATE_HZ as i32);
        audio_enc.set_channel_layout(ChannelLayout::STEREO);
        audio_enc.set_format(Sample::F32(SampleType::Planar));
        audio_enc.set_bit_rate((config.audio_bitrate_kbps as usize).saturating_mul(1000));
        audio_enc.set_time_base(AUDIO_TIME_BASE);
        audio_enc.set_flags(codec::Flags::GLOBAL_HEADER);

        let opened_audio = audio_enc.open_as(aac_codec)?;
        let audio_frame_samples = (opened_audio.frame_size() as usize).max(1024);

        let video_params = codec::Parameters::from(&opened_video);
        let audio_params = codec::Parameters::from(&opened_audio);

        info!(
            encoder = codec_name,
            width = config.width,
            height = config.height,
            "shared output session encoders ready"
        );

        return Ok(SharedEncoders {
            active_encoder: candidate,
            video_encoder: opened_video,
            video_params,
            video_pix_fmt: pix_fmt,
            audio_encoder: opened_audio,
            audio_params,
            audio_frame_samples,
            audio_mix_cons,
            audio_pcm_accum: Vec::with_capacity(audio_frame_samples * STEREO_CHANNELS * 4),
            audio_samples_written: 0,
        });
    }

    Err(EncoderError::NoVideoEncoder(last_err))
}

#[allow(clippy::too_many_arguments)]
fn run_session_worker(
    config: OutputSessionConfig,
    video_rx: mpsc::Receiver<EncodedVideoInput>,
    recycle_tx: mpsc::SyncSender<Vec<u8>>,
    cmd_rx: mpsc::Receiver<SessionCommand>,
    audio_mix_cons: AudioRingConsumer,
    startup_tx: mpsc::SyncSender<Result<ActiveVideoEncoder>>,
    stop_flag: Arc<AtomicBool>,
    telemetry: Arc<AtomicTelemetry>,
) {
    let mut shared = match open_shared_encoders(&config, audio_mix_cons) {
        Ok(s) => {
            let _ = startup_tx.send(Ok(s.active_encoder));
            s
        }
        Err(err) => {
            let _ = startup_tx.send(Err(err));
            return;
        }
    };

    let mut recording_sink: Option<MuxerSink> = None;
    let mut streaming_sink: Option<MuxerSink> = None;
    let mut replay_buffer: Option<ReplayPacketBuffer> = None;

    let mut sws_ctx: Option<(u32, u32, SwsContext)> = None;
    let mut rgba_scratch: Option<frame::Video> = None;
    let mut yuv_frame = frame::Video::new(shared.video_pix_fmt, config.width, config.height);
    let mut last_video_pts: i64 = -1;
    let mut fps_win_start = Instant::now();
    let mut fps_win_frames = 0u32;
    let mut audio_scratch = [0.0_f32; 4096];

    loop {
        // 1. Handle dynamic commands (start/stop recording, streaming, replay buffer).
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SessionCommand::StartRecording {
                    output_path,
                    audio_bitrate_kbps,
                    extra_audio_tracks,
                    reply,
                } => {
                    if let Some(old) = recording_sink.take() {
                        let _ = old.close();
                    }
                    let res = MuxerSink::open_file(
                        output_path,
                        &shared.video_params,
                        &shared.audio_params,
                        audio_bitrate_kbps,
                        extra_audio_tracks,
                    );
                    match res {
                        Ok(sink) => {
                            recording_sink = Some(sink);
                            telemetry.record_active.store(true, Ordering::Relaxed);
                            telemetry.chapter_count.store(0, Ordering::Relaxed);
                            if let Ok(mut g) = telemetry.record_error.lock() {
                                *g = None;
                            }
                            let _ = reply.send(Ok(()));
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
                SessionCommand::StopRecording { reply } => {
                    let res = if let Some(sink) = recording_sink.take() {
                        sink.close()
                    } else {
                        Err(EncoderError::InvalidConfig(
                            "aucun enregistrement actif".to_owned(),
                        ))
                    };
                    telemetry.record_active.store(false, Ordering::Relaxed);
                    telemetry.record_elapsed_ms.store(0, Ordering::Relaxed);
                    telemetry.chapter_count.store(0, Ordering::Relaxed);
                    let _ = reply.send(res);
                }
                SessionCommand::StartStreaming {
                    protocol,
                    server_url,
                    stream_key,
                    reply,
                } => {
                    if let Some(old) = streaming_sink.take() {
                        let _ = old.close();
                    }
                    match MuxerSink::open_stream(
                        protocol,
                        &server_url,
                        &stream_key,
                        &shared.video_params,
                        &shared.audio_params,
                    ) {
                        Ok(sink) => {
                            streaming_sink = Some(sink);
                            telemetry.stream_active.store(true, Ordering::Relaxed);
                            telemetry.stream_kbps.store(0, Ordering::Relaxed);
                            if let Ok(mut g) = telemetry.stream_error.lock() {
                                *g = None;
                            }
                            let _ = reply.send(Ok(()));
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
                SessionCommand::StopStreaming { reply } => {
                    let res = if let Some(sink) = streaming_sink.take() {
                        sink.close().map(|_| ())
                    } else {
                        Ok(())
                    };
                    telemetry.stream_active.store(false, Ordering::Relaxed);
                    telemetry.stream_kbps.store(0, Ordering::Relaxed);
                    telemetry.stream_elapsed_ms.store(0, Ordering::Relaxed);
                    let _ = reply.send(res);
                }
                SessionCommand::SetReplayBuffer {
                    enabled,
                    duration_secs,
                } => {
                    if enabled {
                        let win = Duration::from_secs(u64::from(duration_secs.clamp(15, 300)));
                        match replay_buffer.as_mut() {
                            Some(rb) => rb.set_window(win),
                            None => replay_buffer = Some(ReplayPacketBuffer::new(win)),
                        }
                        telemetry.replay_active.store(true, Ordering::Relaxed);
                    } else {
                        replay_buffer = None;
                        telemetry.replay_active.store(false, Ordering::Relaxed);
                        telemetry.replay_ram_bytes.store(0, Ordering::Relaxed);
                        telemetry.replay_cached_tenths.store(0, Ordering::Relaxed);
                    }
                }
                SessionCommand::SaveReplay { output_path, reply } => {
                    let res = match replay_buffer.as_ref() {
                        Some(rb) => rb.snapshot(
                            shared.video_params.clone(),
                            shared.audio_params.clone(),
                            VIDEO_TIME_BASE,
                            AUDIO_TIME_BASE,
                        ),
                        None => Err(EncoderError::ReplayBufferEmpty),
                    };
                    match res {
                        Ok(snapshot) => {
                            // Spawn background writer so Replay saving never pauses live outputs.
                            let target = output_path.clone();
                            let _ = std::thread::Builder::new()
                                .name("vexs-replay-writer".to_owned())
                                .spawn(move || {
                                    if let Err(err) = snapshot.write_to_file(&target) {
                                        warn!(error = %err, "failed to write replay file");
                                    } else {
                                        info!(path = %target.display(), "saved replay buffer clip");
                                    }
                                });
                            let _ = reply.send(Ok(output_path));
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
                SessionCommand::AddChapter { title, reply } => {
                    let res = if let Some(rec) = recording_sink.as_mut() {
                        let start_ms = rec.started_at.elapsed().as_millis() as u64;
                        let id = (rec.chapters.len() + 1) as i64;
                        let marker = ChapterMarker {
                            id,
                            start_ms,
                            title: if title.trim().is_empty() {
                                format!("Chapitre {id}")
                            } else {
                                title
                            },
                        };
                        rec.chapters.push(marker.clone());
                        telemetry
                            .chapter_count
                            .store(rec.chapters.len() as u32, Ordering::Relaxed);
                        Ok(marker)
                    } else {
                        Err(EncoderError::InvalidConfig(
                            "démarrez un enregistrement pour ajouter un chapitre".to_owned(),
                        ))
                    };
                    let _ = reply.send(res);
                }
                SessionCommand::Shutdown => {
                    if let Some(rec) = recording_sink.take() {
                        let _ = rec.close();
                    }
                    if let Some(stream) = streaming_sink.take() {
                        let _ = stream.close();
                    }
                    telemetry.record_active.store(false, Ordering::Relaxed);
                    telemetry.stream_active.store(false, Ordering::Relaxed);
                    telemetry.replay_active.store(false, Ordering::Relaxed);
                    return;
                }
            }
        }

        // 2. Drain and encode shared main-mix audio (kept drained even if idle so ring stays fresh).
        let audio_packets = drain_shared_audio(&mut shared, &mut audio_scratch);
        for apkt in &audio_packets {
            fanout_audio_packet(
                apkt,
                &mut recording_sink,
                &mut streaming_sink,
                &mut replay_buffer,
                &telemetry,
            );
        }

        if let Some(rec) = recording_sink.as_mut()
            && let Err(err) = rec.drain_extra_audio(&mut audio_scratch, false)
        {
            warn!(error = %err, "extra audio recording track error");
            if let Ok(mut g) = telemetry.record_error.lock() {
                *g = Some(err.to_string());
            }
            if let Some(failed) = recording_sink.take() {
                let _ = failed.close();
            }
            telemetry.record_active.store(false, Ordering::Relaxed);
        }

        // 3. Receive and encode next video frame (or update telemetry on timeout).
        match video_rx.recv_timeout(Duration::from_millis(8)) {
            Ok(input) => {
                let encode_res = encode_shared_video(
                    &mut shared,
                    &mut sws_ctx,
                    &mut rgba_scratch,
                    &mut yuv_frame,
                    &config,
                    &input,
                    &mut last_video_pts,
                );
                let _ = recycle_tx.try_send(input.data);
                match encode_res {
                    Ok(vpkt_list) => {
                        for vpkt in &vpkt_list {
                            fanout_video_packet(
                                vpkt,
                                &mut recording_sink,
                                &mut streaming_sink,
                                &mut replay_buffer,
                                &telemetry,
                            );
                        }
                        fps_win_frames += 1;
                        let elapsed = fps_win_start.elapsed();
                        if elapsed >= Duration::from_millis(500) {
                            let fps = fps_win_frames as f32 / elapsed.as_secs_f32();
                            telemetry
                                .encoded_fps_tenths
                                .store((fps.max(0.0) * 10.0).round() as u32, Ordering::Relaxed);
                            fps_win_frames = 0;
                            fps_win_start = Instant::now();
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "shared video encode failed");
                        break;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        update_sink_telemetry(
            &recording_sink,
            &mut streaming_sink,
            &replay_buffer,
            &telemetry,
        );
    }

    if let Some(rec) = recording_sink.take() {
        let _ = rec.close();
    }
    if let Some(stream) = streaming_sink.take() {
        let _ = stream.close();
    }
    telemetry.record_active.store(false, Ordering::Relaxed);
    telemetry.stream_active.store(false, Ordering::Relaxed);
    telemetry.replay_active.store(false, Ordering::Relaxed);
}

fn fanout_video_packet(
    pkt: &BufferedPacket,
    recording: &mut Option<MuxerSink>,
    streaming: &mut Option<MuxerSink>,
    replay: &mut Option<ReplayPacketBuffer>,
    telemetry: &AtomicTelemetry,
) {
    if let Some(rb) = replay.as_mut() {
        rb.push(pkt.clone());
    }
    if let Some(rec) = recording.as_mut()
        && let Err(err) = rec.write_video_packet(pkt)
    {
        warn!(error = %err, "recording video write error");
        if let Ok(mut g) = telemetry.record_error.lock() {
            *g = Some(err.to_string());
        }
        *recording = None;
        telemetry.record_active.store(false, Ordering::Relaxed);
    }
    if let Some(st) = streaming.as_mut()
        && let Err(err) = st.write_video_packet(pkt)
    {
        warn!(error = %err, "streaming video write error");
        if let Ok(mut g) = telemetry.stream_error.lock() {
            *g = Some(err.to_string());
        }
        *streaming = None;
        telemetry.stream_active.store(false, Ordering::Relaxed);
    }
}

fn fanout_audio_packet(
    pkt: &BufferedPacket,
    recording: &mut Option<MuxerSink>,
    streaming: &mut Option<MuxerSink>,
    replay: &mut Option<ReplayPacketBuffer>,
    telemetry: &AtomicTelemetry,
) {
    if let Some(rb) = replay.as_mut() {
        rb.push(pkt.clone());
    }
    if let Some(rec) = recording.as_mut()
        && let Err(err) = rec.write_audio_packet(pkt)
    {
        warn!(error = %err, "recording audio write error");
        if let Ok(mut g) = telemetry.record_error.lock() {
            *g = Some(err.to_string());
        }
        *recording = None;
        telemetry.record_active.store(false, Ordering::Relaxed);
    }
    if let Some(st) = streaming.as_mut()
        && let Err(err) = st.write_audio_packet(pkt)
    {
        warn!(error = %err, "streaming audio write error");
        if let Ok(mut g) = telemetry.stream_error.lock() {
            *g = Some(err.to_string());
        }
        *streaming = None;
        telemetry.stream_active.store(false, Ordering::Relaxed);
    }
}

fn update_sink_telemetry(
    recording: &Option<MuxerSink>,
    streaming: &mut Option<MuxerSink>,
    replay: &Option<ReplayPacketBuffer>,
    telemetry: &AtomicTelemetry,
) {
    if let Some(rec) = recording {
        telemetry.record_elapsed_ms.store(
            rec.started_at.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );
    }
    if let Some(st) = streaming.as_mut() {
        telemetry.stream_elapsed_ms.store(
            st.started_at.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );
        let win_elapsed = st.bytes_win_start.elapsed();
        if win_elapsed >= Duration::from_millis(500) {
            let kbps = ((st.bytes_win_accum as f64 * 8.0) / 1000.0 / win_elapsed.as_secs_f64())
                .round() as u32;
            telemetry.stream_kbps.store(kbps, Ordering::Relaxed);
            st.bytes_win_accum = 0;
            st.bytes_win_start = Instant::now();
        }
    }
    if let Some(rb) = replay {
        telemetry
            .replay_ram_bytes
            .store(rb.ram_bytes(), Ordering::Relaxed);
        telemetry.replay_cached_tenths.store(
            (rb.cached_duration_secs() * 10.0).round() as u32,
            Ordering::Relaxed,
        );
    }
}

fn encode_shared_video(
    shared: &mut SharedEncoders,
    sws_ctx: &mut Option<(u32, u32, SwsContext)>,
    rgba_scratch: &mut Option<frame::Video>,
    yuv_frame: &mut frame::Video,
    config: &OutputSessionConfig,
    input: &EncodedVideoInput,
    last_video_pts: &mut i64,
) -> Result<Vec<BufferedPacket>> {
    let mut out = Vec::new();
    if !populate_yuv_video_frame(
        input,
        shared.video_pix_fmt,
        config.width,
        config.height,
        sws_ctx,
        rgba_scratch,
        yuv_frame,
    )? {
        return Ok(out);
    }

    let raw_pts = ((u128::from(input.timestamp_ns) * 90_000) / 1_000_000_000) as i64;
    let pts = raw_pts.max(*last_video_pts + 1);
    *last_video_pts = pts;
    yuv_frame.set_pts(Some(pts));

    shared.video_encoder.send_frame(yuv_frame)?;
    let mut pkt = Packet::empty();
    while shared.video_encoder.receive_packet(&mut pkt).is_ok() {
        let is_key = pkt.is_key();
        let raw_p = pkt.pts().unwrap_or(pts);
        let raw_d = pkt.dts().unwrap_or(raw_p);
        let byte_len = pkt.size();
        out.push(BufferedPacket {
            packet: pkt.clone(),
            is_video: true,
            is_key,
            pts_90k: raw_p,
            dts_90k: raw_d,
            raw_pts: raw_p,
            raw_dts: raw_d,
            byte_len,
        });
    }
    Ok(out)
}

fn drain_shared_audio(
    shared: &mut SharedEncoders,
    scratch: &mut [f32; 4096],
) -> Vec<BufferedPacket> {
    let mut out = Vec::new();
    loop {
        let n = drain_ring_samples(&mut shared.audio_mix_cons, scratch);
        if n == 0 {
            break;
        }
        shared.audio_pcm_accum.extend_from_slice(&scratch[..n]);
    }

    let needed = shared.audio_frame_samples * STEREO_CHANNELS;
    while shared.audio_pcm_accum.len() >= needed {
        let mut audio_frame = frame::Audio::new(
            Sample::F32(SampleType::Planar),
            shared.audio_frame_samples,
            ChannelLayout::STEREO,
        );
        audio_frame.set_rate(SAMPLE_RATE_HZ);
        let pts_samples = shared.audio_samples_written;
        audio_frame.set_pts(Some(pts_samples));

        {
            let left = audio_frame.plane_mut::<f32>(0);
            for (dst, pair) in left
                .iter_mut()
                .zip(shared.audio_pcm_accum[..needed].as_chunks::<2>().0.iter())
            {
                *dst = pair[0];
            }
        }
        {
            let right = audio_frame.plane_mut::<f32>(1);
            for (dst, pair) in right
                .iter_mut()
                .zip(shared.audio_pcm_accum[..needed].as_chunks::<2>().0.iter())
            {
                *dst = pair[1];
            }
        }

        if shared.audio_encoder.send_frame(&audio_frame).is_ok() {
            let mut pkt = Packet::empty();
            while shared.audio_encoder.receive_packet(&mut pkt).is_ok() {
                let raw_p = pkt.pts().unwrap_or(pts_samples);
                let raw_d = pkt.dts().unwrap_or(raw_p);
                let pts_90k = (i128::from(raw_p) * 90_000 / i128::from(SAMPLE_RATE_HZ)) as i64;
                let dts_90k = (i128::from(raw_d) * 90_000 / i128::from(SAMPLE_RATE_HZ)) as i64;
                let byte_len = pkt.size();
                out.push(BufferedPacket {
                    packet: pkt.clone(),
                    is_video: false,
                    is_key: true,
                    pts_90k,
                    dts_90k,
                    raw_pts: raw_p,
                    raw_dts: raw_d,
                    byte_len,
                });
            }
        }

        shared.audio_pcm_accum.drain(..needed);
        shared.audio_samples_written += shared.audio_frame_samples as i64;
    }

    out
}

fn write_aac_frame(
    encoder: &mut encoder::Audio,
    octx: &mut format::context::Output,
    stream_index: usize,
    ost_time_base: Rational,
    frame_samples: usize,
    interleaved_stereo: &[f32],
    pts_samples: i64,
) -> Result<()> {
    let mut audio_frame = frame::Audio::new(
        Sample::F32(SampleType::Planar),
        frame_samples,
        ChannelLayout::STEREO,
    );
    audio_frame.set_rate(SAMPLE_RATE_HZ);
    audio_frame.set_pts(Some(pts_samples));

    {
        let left = audio_frame.plane_mut::<f32>(0);
        for (dst, pair) in left
            .iter_mut()
            .zip(interleaved_stereo.as_chunks::<2>().0.iter())
        {
            *dst = pair[0];
        }
    }
    {
        let right = audio_frame.plane_mut::<f32>(1);
        for (dst, pair) in right
            .iter_mut()
            .zip(interleaved_stereo.as_chunks::<2>().0.iter())
        {
            *dst = pair[1];
        }
    }

    encoder.send_frame(&audio_frame)?;
    let mut pkt = Packet::empty();
    while encoder.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(stream_index);
        pkt.rescale_ts(AUDIO_TIME_BASE, ost_time_base);
        pkt.write_interleaved(octx)?;
    }
    Ok(())
}
