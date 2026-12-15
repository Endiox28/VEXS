//! Synchronized FFmpeg video (NVENC / VA-API / libx264) + AAC audio recording worker.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::sample::{Sample, Type as SampleType};
use ffmpeg_next::software::scaling::{Context as SwsContext, Flags as SwsFlags};
use ffmpeg_next::{ChannelLayout, Dictionary, Packet, Rational, codec, encoder, format, frame};
use mantis_audio::{SAMPLE_RATE_HZ, STEREO_CHANNELS};
use mantis_core::VideoEncoderPreference;
use mantis_platform::{AudioRingConsumer, drain_ring_samples};
use tracing::{info, warn};

use crate::error::{EncoderError, Result};
use crate::probe::{ActiveVideoEncoder, candidate_order, ensure_ffmpeg_init};

const VIDEO_TIME_BASE: Rational = Rational(1, 90_000);
const AUDIO_TIME_BASE: Rational = Rational(1, SAMPLE_RATE_HZ as i32);

/// Raw RGBA8 video frame submitted to the recording pipeline.
#[derive(Debug)]
pub struct EncodedVideoInput {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Monotonic timestamp in nanoseconds relative to recording start.
    pub timestamp_ns: u64,
    /// Tightly packed `Rgba8` pixel buffer (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Configuration for starting a local recording session.
#[derive(Debug, Clone)]
pub struct RecordingJobConfig {
    /// Destination `.mkv` or `.mp4` file path.
    pub output_path: PathBuf,
    /// Video width in pixels (rounded down to an even number for 4:2:0 chroma subsampling).
    pub width: u32,
    /// Video height in pixels (rounded down to an even number for 4:2:0 chroma subsampling).
    pub height: u32,
    /// Target frame rate numerator (e.g. `60`).
    pub fps_num: u32,
    /// Target frame rate denominator (e.g. `1`).
    pub fps_den: u32,
    /// Target video bitrate in kbps.
    pub video_bitrate_kbps: u32,
    /// Target AAC bitrate in kbps.
    pub audio_bitrate_kbps: u32,
    /// Preferred H.264 encoder backend.
    pub encoder_preference: VideoEncoderPreference,
}

/// Live recording statistics read lock-free by the UI.
#[derive(Debug, Clone)]
pub struct RecordingStats {
    /// Active H.264 backend actually opened.
    pub active_encoder: ActiveVideoEncoder,
    /// Output file path.
    pub output_path: PathBuf,
    /// Total encoded video frames written.
    pub frames_encoded: u64,
    /// Measured encoding rate in frames per second.
    pub encoded_fps: f32,
    /// Elapsed recording duration.
    pub elapsed: Duration,
    /// Background error message if encoding aborted.
    pub error: Option<String>,
}

#[derive(Debug)]
struct AtomicRecordingStats {
    frames_encoded: AtomicU64,
    encoded_fps_tenths: AtomicU32,
    elapsed_ms: AtomicU64,
    error: Mutex<Option<String>>,
}

impl Default for AtomicRecordingStats {
    fn default() -> Self {
        Self {
            frames_encoded: AtomicU64::new(0),
            encoded_fps_tenths: AtomicU32::new(0),
            elapsed_ms: AtomicU64::new(0),
            error: Mutex::new(None),
        }
    }
}

/// Handle controlling a running FFmpeg recording session.
pub struct RecordingHandle {
    video_tx: Option<mpsc::SyncSender<EncodedVideoInput>>,
    stop_flag: Arc<AtomicBool>,
    active_encoder: ActiveVideoEncoder,
    output_path: PathBuf,
    stats: Arc<AtomicRecordingStats>,
    worker: Option<JoinHandle<()>>,
}

impl RecordingHandle {
    /// Opens the output container and starts the encoding thread.
    ///
    /// `audio_mix_cons` provides the 48 kHz stereo mixed PCM stream; `extra_audio_tracks`
    /// optionally records isolated per-track audio streams (useful for `.mkv` multitrack).
    pub fn start(
        job: RecordingJobConfig,
        audio_mix_cons: AudioRingConsumer,
        extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
    ) -> Result<Self> {
        ensure_ffmpeg_init()?;

        let even_w = job.width & !1;
        let even_h = job.height & !1;
        if even_w < 2 || even_h < 2 || job.fps_num == 0 || job.fps_den == 0 {
            return Err(EncoderError::InvalidConfig(format!(
                "invalid video geometry/fps: {}x{} @ {}/{}",
                job.width, job.height, job.fps_num, job.fps_den
            )));
        }

        if let Some(parent) = job.output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| EncoderError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut normalized_job = job;
        normalized_job.width = even_w;
        normalized_job.height = even_h;

        let (video_tx, video_rx) = mpsc::sync_channel::<EncodedVideoInput>(4);
        let (startup_tx, startup_rx) = mpsc::sync_channel::<Result<ActiveVideoEncoder>>(1);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(AtomicRecordingStats::default());

        let worker_stop = Arc::clone(&stop_flag);
        let worker_stats = Arc::clone(&stats);
        let output_path_clone = normalized_job.output_path.clone();

        let worker = std::thread::Builder::new()
            .name("mantis-ffmpeg-encoder".to_owned())
            .spawn(move || {
                run_encoder_worker(
                    normalized_job,
                    video_rx,
                    audio_mix_cons,
                    extra_audio_tracks,
                    startup_tx,
                    worker_stop,
                    worker_stats,
                );
            })
            .map_err(|source| EncoderError::Io {
                path: output_path_clone.clone(),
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
            stop_flag,
            active_encoder,
            output_path: output_path_clone,
            stats,
            worker: Some(worker),
        })
    }

    /// Non-blocking submission of a rendered RGBA8 frame to the encoder queue.
    ///
    /// Returns `false` if the encoder queue is temporarily full (drops frame without stalling UI).
    #[must_use]
    pub fn try_push_video_frame(&self, frame: EncodedVideoInput) -> bool {
        let Some(tx) = &self.video_tx else {
            return false;
        };
        tx.try_send(frame).is_ok()
    }

    /// Returns current encoding statistics for UI display.
    #[must_use]
    pub fn stats(&self) -> RecordingStats {
        let error = self.stats.error.lock().ok().and_then(|g| g.clone());
        RecordingStats {
            active_encoder: self.active_encoder,
            output_path: self.output_path.clone(),
            frames_encoded: self.stats.frames_encoded.load(Ordering::Relaxed),
            encoded_fps: self.stats.encoded_fps_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            elapsed: Duration::from_millis(self.stats.elapsed_ms.load(Ordering::Relaxed)),
            error,
        }
    }

    /// Finalizes the recording, flushes all delayed packets, and writes the container trailer.
    pub fn stop(&mut self) -> Result<()> {
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = self.video_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(guard) = self.stats.error.lock()
            && let Some(err) = guard.as_ref()
        {
            return Err(EncoderError::NoVideoEncoder(err.clone()));
        }
        Ok(())
    }
}

impl Drop for RecordingHandle {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct OpenedAudioTrack {
    stream_index: usize,
    encoder: encoder::Audio,
    consumer: AudioRingConsumer,
    pcm_accum: Vec<f32>,
    frame_samples: usize,
    samples_written: i64,
    ost_time_base: Rational,
}

struct OpenedPipeline {
    octx: format::context::Output,
    active_encoder: ActiveVideoEncoder,
    video_stream_index: usize,
    video_encoder: encoder::Video,
    video_ost_time_base: Rational,
    video_pix_fmt: ffmpeg::format::Pixel,
    audio_tracks: Vec<OpenedAudioTrack>,
}

fn open_pipeline(
    job: &RecordingJobConfig,
    audio_mix_cons: AudioRingConsumer,
    extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
) -> Result<OpenedPipeline> {
    let mut last_err = String::new();

    for candidate in candidate_order(job.encoder_preference) {
        let codec_name = candidate.ffmpeg_name();
        if encoder::find_by_name(codec_name).is_none() {
            last_err.push_str(&format!("{codec_name}: introuvable; "));
            continue;
        }

        // Open a fresh Output context per candidate so failed streams never pollute write_header().
        let mut octx = format::output(&job.output_path)?;
        let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);

        let single_pref = match candidate {
            ActiveVideoEncoder::Nvenc => VideoEncoderPreference::Nvenc,
            ActiveVideoEncoder::Vaapi => VideoEncoderPreference::Vaapi,
            ActiveVideoEncoder::SoftwareX264 => VideoEncoderPreference::SoftwareX264,
        };
        let mut candidate_job = job.clone();
        candidate_job.encoder_preference = single_pref;

        // Try opening specifically this candidate without touching fallback inside helper.
        let codec = encoder::find_by_name(codec_name);
        let Some(codec) = codec else {
            continue;
        };
        let mut ost = octx.add_stream(codec)?;
        let video_stream_index = ost.index();
        let mut video_enc = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        let pix_fmt = candidate.pixel_format();
        video_enc.set_width(job.width);
        video_enc.set_height(job.height);
        video_enc.set_format(pix_fmt);
        video_enc.set_time_base(VIDEO_TIME_BASE);
        video_enc.set_frame_rate(Some(Rational(job.fps_num as i32, job.fps_den as i32)));
        video_enc.set_bit_rate((job.video_bitrate_kbps as usize).saturating_mul(1000));
        video_enc.set_gop((job.fps_num / job.fps_den.max(1)).clamp(15, 120));
        video_enc.set_max_b_frames(0);
        if global_header {
            video_enc.set_flags(codec::Flags::GLOBAL_HEADER);
        }

        let mut opts = Dictionary::new();
        match candidate {
            ActiveVideoEncoder::SoftwareX264 => {
                opts.set("preset", "veryfast");
                opts.set("tune", "zerolatency");
            }
            ActiveVideoEncoder::Nvenc => {
                opts.set("preset", "p4");
                opts.set("tune", "ll");
            }
            ActiveVideoEncoder::Vaapi => {
                opts.set("rc_mode", "CBR");
            }
        }

        let video_encoder = match video_enc.open_as_with(codec, opts) {
            Ok(opened) => {
                ost.set_parameters(&opened);
                ost.set_time_base(VIDEO_TIME_BASE);
                opened
            }
            Err(err) => {
                warn!(encoder = codec_name, error = %err, "encoder candidate rejected, falling back");
                last_err.push_str(&format!("{codec_name}: {err}; "));
                let _ = fs::remove_file(&job.output_path);
                continue;
            }
        };

        // Open AAC main mix + any optional isolated multitrack audio streams.
        let mut audio_tracks = Vec::with_capacity(1 + extra_audio_tracks.len());
        audio_tracks.push(open_aac_stream(
            &mut octx,
            job.audio_bitrate_kbps,
            global_header,
            audio_mix_cons,
            "Main Mix",
        )?);
        for (title, cons) in extra_audio_tracks {
            audio_tracks.push(open_aac_stream(
                &mut octx,
                job.audio_bitrate_kbps,
                global_header,
                cons,
                &title,
            )?);
        }

        octx.write_header()?;

        let video_ost_time_base = octx
            .stream(video_stream_index)
            .map_or(VIDEO_TIME_BASE, |s| s.time_base());
        for track in &mut audio_tracks {
            track.ost_time_base = octx
                .stream(track.stream_index)
                .map_or(AUDIO_TIME_BASE, |s| s.time_base());
        }

        info!(
            encoder = codec_name,
            output = %job.output_path.display(),
            "recording pipeline initialized"
        );
        return Ok(OpenedPipeline {
            octx,
            active_encoder: candidate,
            video_stream_index,
            video_encoder,
            video_ost_time_base,
            video_pix_fmt: pix_fmt,
            audio_tracks,
        });
    }

    Err(EncoderError::NoVideoEncoder(last_err))
}

fn open_aac_stream(
    octx: &mut format::context::Output,
    bitrate_kbps: u32,
    global_header: bool,
    consumer: AudioRingConsumer,
    title: &str,
) -> Result<OpenedAudioTrack> {
    let aac_codec = encoder::find_by_name("aac")
        .or_else(|| encoder::find(codec::Id::AAC))
        .ok_or_else(|| EncoderError::NoAudioEncoder("AAC codec not found".to_owned()))?;

    let mut ost = octx.add_stream(aac_codec)?;
    let stream_index = ost.index();
    let mut enc = codec::context::Context::new_with_codec(aac_codec)
        .encoder()
        .audio()?;

    enc.set_rate(SAMPLE_RATE_HZ as i32);
    enc.set_channel_layout(ChannelLayout::STEREO);
    enc.set_format(Sample::F32(SampleType::Planar));
    enc.set_bit_rate((bitrate_kbps as usize).saturating_mul(1000));
    enc.set_time_base(AUDIO_TIME_BASE);

    if global_header {
        enc.set_flags(codec::Flags::GLOBAL_HEADER);
    }

    let opened = enc.open_as(aac_codec)?;
    let frame_samples = (opened.frame_size() as usize).max(1024);
    ost.set_parameters(&opened);
    ost.set_time_base(AUDIO_TIME_BASE);
    let mut meta = Dictionary::new();
    meta.set("title", title);
    ost.set_metadata(meta);

    Ok(OpenedAudioTrack {
        stream_index,
        encoder: opened,
        consumer,
        pcm_accum: Vec::with_capacity(frame_samples * STEREO_CHANNELS * 4),
        frame_samples,
        samples_written: 0,
        ost_time_base: AUDIO_TIME_BASE,
    })
}

fn run_encoder_worker(
    job: RecordingJobConfig,
    video_rx: mpsc::Receiver<EncodedVideoInput>,
    audio_mix_cons: AudioRingConsumer,
    extra_audio_tracks: Vec<(String, AudioRingConsumer)>,
    startup_tx: mpsc::SyncSender<Result<ActiveVideoEncoder>>,
    stop_flag: Arc<AtomicBool>,
    stats: Arc<AtomicRecordingStats>,
) {
    let mut pipe = match open_pipeline(&job, audio_mix_cons, extra_audio_tracks) {
        Ok(p) => {
            let _ = startup_tx.send(Ok(p.active_encoder));
            p
        }
        Err(err) => {
            let msg = err.to_string();
            if let Ok(mut guard) = stats.error.lock() {
                *guard = Some(msg);
            }
            let _ = startup_tx.send(Err(err));
            return;
        }
    };

    let mut sws_ctx: Option<(u32, u32, SwsContext)> = None;
    let mut yuv_frame = frame::Video::new(pipe.video_pix_fmt, job.width, job.height);
    let mut last_video_pts: i64 = -1;
    let start_instant = Instant::now();
    let mut fps_win_start = Instant::now();
    let mut fps_win_frames = 0u32;
    let mut audio_drain_scratch = [0.0_f32; 4096];

    loop {
        stats.elapsed_ms.store(
            start_instant.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );

        // Drain available audio samples continuously so audio ring buffers never overflow.
        if let Err(err) = drain_and_encode_audio(&mut pipe, &mut audio_drain_scratch, false) {
            record_worker_error(&stats, &err);
            break;
        }

        match video_rx.recv_timeout(Duration::from_millis(8)) {
            Ok(input) => {
                if let Err(err) = encode_video_frame(
                    &mut pipe,
                    &mut sws_ctx,
                    &mut yuv_frame,
                    &job,
                    &input,
                    &mut last_video_pts,
                ) {
                    record_worker_error(&stats, &err);
                    break;
                }

                let total = stats.frames_encoded.fetch_add(1, Ordering::Relaxed) + 1;
                let _ = total;
                fps_win_frames += 1;
                let win_elapsed = fps_win_start.elapsed();
                if win_elapsed >= Duration::from_millis(500) {
                    let fps = fps_win_frames as f32 / win_elapsed.as_secs_f32();
                    stats
                        .encoded_fps_tenths
                        .store((fps.max(0.0) * 10.0).round() as u32, Ordering::Relaxed);
                    fps_win_frames = 0;
                    fps_win_start = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break;
            }
        }
    }

    // Flush remaining audio + delayed encoder packets + container trailer.
    if let Err(err) = drain_and_encode_audio(&mut pipe, &mut audio_drain_scratch, true) {
        record_worker_error(&stats, &err);
    }
    if let Err(err) = flush_encoders(&mut pipe) {
        record_worker_error(&stats, &err);
    }
}

fn record_worker_error(stats: &AtomicRecordingStats, err: &EncoderError) {
    warn!(error = %err, "encoder worker error");
    if let Ok(mut guard) = stats.error.lock()
        && guard.is_none()
    {
        *guard = Some(err.to_string());
    }
}

fn encode_video_frame(
    pipe: &mut OpenedPipeline,
    sws_ctx: &mut Option<(u32, u32, SwsContext)>,
    yuv_frame: &mut frame::Video,
    job: &RecordingJobConfig,
    input: &EncodedVideoInput,
    last_video_pts: &mut i64,
) -> Result<()> {
    if input.width == 0 || input.height == 0 {
        return Ok(());
    }
    let expected = (input.width as usize)
        .saturating_mul(input.height as usize)
        .saturating_mul(4);
    if input.rgba.len() < expected {
        return Ok(());
    }

    let needs_new_sws = sws_ctx
        .as_ref()
        .is_none_or(|(w, h, _)| *w != input.width || *h != input.height);
    if needs_new_sws {
        let ctx = SwsContext::get(
            ffmpeg::format::Pixel::RGBA,
            input.width,
            input.height,
            pipe.video_pix_fmt,
            job.width,
            job.height,
            SwsFlags::BILINEAR,
        )?;
        *sws_ctx = Some((input.width, input.height, ctx));
    }

    let mut src_frame = frame::Video::new(ffmpeg::format::Pixel::RGBA, input.width, input.height);
    let src_row_bytes = (input.width as usize) * 4;
    let dst_stride = src_frame.stride(0);
    let dst_data = src_frame.data_mut(0);
    for row in 0..input.height as usize {
        let s_off = row * src_row_bytes;
        let d_off = row * dst_stride;
        if d_off + src_row_bytes <= dst_data.len() && s_off + src_row_bytes <= input.rgba.len() {
            dst_data[d_off..d_off + src_row_bytes]
                .copy_from_slice(&input.rgba[s_off..s_off + src_row_bytes]);
        }
    }

    if let Some((_, _, ctx)) = sws_ctx.as_mut() {
        ctx.run(&src_frame, yuv_frame)?;
    }

    let raw_pts = ((u128::from(input.timestamp_ns) * 90_000) / 1_000_000_000) as i64;
    let pts = raw_pts.max(*last_video_pts + 1);
    *last_video_pts = pts;
    yuv_frame.set_pts(Some(pts));

    pipe.video_encoder.send_frame(yuv_frame)?;
    let mut pkt = Packet::empty();
    while pipe.video_encoder.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(pipe.video_stream_index);
        pkt.rescale_ts(VIDEO_TIME_BASE, pipe.video_ost_time_base);
        pkt.write_interleaved(&mut pipe.octx)?;
    }
    Ok(())
}

fn drain_and_encode_audio(
    pipe: &mut OpenedPipeline,
    scratch: &mut [f32; 4096],
    flush_tail: bool,
) -> Result<()> {
    for track in &mut pipe.audio_tracks {
        loop {
            let n = drain_ring_samples(&mut track.consumer, scratch);
            if n == 0 {
                break;
            }
            track.pcm_accum.extend_from_slice(&scratch[..n]);
        }

        let needed_samples = track.frame_samples * STEREO_CHANNELS;
        while track.pcm_accum.len() >= needed_samples {
            encode_one_aac_frame(
                &mut track.encoder,
                &mut pipe.octx,
                track.stream_index,
                track.ost_time_base,
                track.frame_samples,
                &track.pcm_accum[..needed_samples],
                track.samples_written,
            )?;
            track.pcm_accum.drain(..needed_samples);
            track.samples_written += track.frame_samples as i64;
        }

        if flush_tail && !track.pcm_accum.is_empty() {
            track.pcm_accum.resize(needed_samples, 0.0);
            encode_one_aac_frame(
                &mut track.encoder,
                &mut pipe.octx,
                track.stream_index,
                track.ost_time_base,
                track.frame_samples,
                &track.pcm_accum[..needed_samples],
                track.samples_written,
            )?;
            track.pcm_accum.clear();
            track.samples_written += track.frame_samples as i64;
        }
    }
    Ok(())
}

fn encode_one_aac_frame(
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

fn flush_encoders(pipe: &mut OpenedPipeline) -> Result<()> {
    pipe.video_encoder.send_eof()?;
    let mut pkt = Packet::empty();
    while pipe.video_encoder.receive_packet(&mut pkt).is_ok() {
        pkt.set_stream(pipe.video_stream_index);
        pkt.rescale_ts(VIDEO_TIME_BASE, pipe.video_ost_time_base);
        pkt.write_interleaved(&mut pipe.octx)?;
    }

    for track in &mut pipe.audio_tracks {
        track.encoder.send_eof()?;
        while track.encoder.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(track.stream_index);
            pkt.rescale_ts(AUDIO_TIME_BASE, track.ost_time_base);
            pkt.write_interleaved(&mut pipe.octx)?;
        }
    }

    pipe.octx.write_trailer()?;
    Ok(())
}
