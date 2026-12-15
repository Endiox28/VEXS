//! Local media file decoding (`MediaFilePlayer`) for video + audio playback via FFmpeg.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::{Pixel, Sample};
use ffmpeg_next::media::Type;
use ffmpeg_next::software::{resampling, scaling};
use ffmpeg_next::util::format::sample::Type as SampleType;
use ffmpeg_next::{ChannelLayout, codec, frame};
use mantis_platform::{
    AudioFormat, AudioRingConsumer, AudioRingProducer, LatestFrameMailbox, PixelFormat,
    RingAudioSource, VideoFrame, create_audio_ring_buffer,
};
use ringbuf::traits::Producer;
use tracing::{debug, warn};

/// Decodes a local video/audio file (`.mp4`, `.mkv`, `.webm`, etc.) on a background thread,
/// feeding video frames (preserving alpha for RGBA/YUVA) into a [`LatestFrameMailbox`] and
/// 48 kHz stereo PCM into an optional [`RingAudioSource`] for the mixer.
pub struct MediaFilePlayer {
    path: PathBuf,
    mailbox: Arc<LatestFrameMailbox>,
    audio_consumer: Option<AudioRingConsumer>,
    playing: Arc<AtomicBool>,
    looping: Arc<AtomicBool>,
    restart_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
}

impl MediaFilePlayer {
    /// Spawns a background FFmpeg decode thread for `path`.
    #[must_use]
    pub fn spawn(path: PathBuf, looping: bool, playing: bool) -> Self {
        let mailbox = Arc::new(LatestFrameMailbox::new());
        let (audio_prod, audio_cons) = create_audio_ring_buffer(48_000 * 2 * 2);
        let playing_flag = Arc::new(AtomicBool::new(playing));
        let looping_flag = Arc::new(AtomicBool::new(looping));
        let restart_flag = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(None));

        let thread_path = path.clone();
        let thread_mailbox = Arc::clone(&mailbox);
        let thread_playing = Arc::clone(&playing_flag);
        let thread_looping = Arc::clone(&looping_flag);
        let thread_restart = Arc::clone(&restart_flag);
        let thread_stop = Arc::clone(&stop_flag);
        let thread_error = Arc::clone(&error);

        let worker = thread::Builder::new()
            .name("mantis-media-player".to_owned())
            .spawn(move || {
                if let Err(err) = run_media_loop(
                    &thread_path,
                    &thread_mailbox,
                    audio_prod,
                    &thread_playing,
                    &thread_looping,
                    &thread_restart,
                    &thread_stop,
                ) {
                    warn!(path = %thread_path.display(), error = %err, "media playback error");
                    if let Ok(mut g) = thread_error.lock() {
                        *g = Some(err);
                    }
                }
            })
            .ok();

        Self {
            path,
            mailbox,
            audio_consumer: Some(audio_cons),
            playing: playing_flag,
            looping: looping_flag,
            restart_flag,
            stop_flag,
            error,
            worker,
        }
    }

    /// Returns the source file path.
    #[must_use]
    pub fn path(&self) -> &PathBuf {
        &self.path
    }

    /// Returns the lock-free mailbox receiving decoded RGBA8 video frames.
    #[must_use]
    pub fn mailbox(&self) -> Arc<LatestFrameMailbox> {
        Arc::clone(&self.mailbox)
    }

    /// Takes ownership of the decoded 48 kHz stereo audio stream as a mixer [`RingAudioSource`].
    pub fn take_audio_source(&mut self, label: impl Into<String>) -> Option<RingAudioSource> {
        self.audio_consumer
            .take()
            .map(|cons| RingAudioSource::new(label, AudioFormat::default(), cons))
    }

    /// Updates playback pause/resume state without restarting the worker.
    pub fn set_playing(&self, playing: bool) {
        self.playing.store(playing, Ordering::Relaxed);
    }

    /// Updates end-of-stream loop setting live.
    pub fn set_looping(&self, looping: bool) {
        self.looping.store(looping, Ordering::Relaxed);
    }

    /// Requests seeking back to the beginning of the media file.
    pub fn restart(&self) {
        self.restart_flag.store(true, Ordering::Release);
        self.playing.store(true, Ordering::Relaxed);
    }

    /// Returns the latest playback error, if decoding failed.
    #[must_use]
    pub fn error_message(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    /// Stops decoding and joins the background worker thread.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MediaFilePlayer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_media_loop(
    path: &PathBuf,
    mailbox: &LatestFrameMailbox,
    mut audio_prod: AudioRingProducer,
    playing: &AtomicBool,
    looping: &AtomicBool,
    restart_flag: &AtomicBool,
    stop_flag: &AtomicBool,
) -> std::result::Result<(), String> {
    ffmpeg::init().map_err(|e| format!("FFmpeg init failed: {e}"))?;

    let mut ictx = ffmpeg::format::input(path).map_err(|e| format!("Ouverture média : {e}"))?;

    let video_stream_idx = ictx.streams().best(Type::Video).map(|s| s.index());
    let audio_stream_idx = ictx.streams().best(Type::Audio).map(|s| s.index());
    if video_stream_idx.is_none() && audio_stream_idx.is_none() {
        return Err("Aucun flux vidéo ou audio trouvé dans le fichier média".to_owned());
    }

    let (mut v_dec, v_tb) = if let Some(idx) = video_stream_idx {
        let stream = ictx
            .stream(idx)
            .ok_or_else(|| "Flux vidéo introuvable".to_owned())?;
        let dec = codec::context::Context::from_parameters(stream.parameters())
            .map_err(|e| format!("Paramètres vidéo : {e}"))?
            .decoder()
            .video()
            .map_err(|e| format!("Décodeur vidéo : {e}"))?;
        let tb = stream.time_base();
        let tb_f = f64::from(tb.numerator()) / f64::from(tb.denominator().max(1));
        (Some((dec, idx)), tb_f)
    } else {
        (None, 1.0 / 1000.0)
    };

    let mut scaler: Option<(scaling::Context, u32, u32, Pixel)> = None;

    let mut audio_ctx = if let Some(idx) = audio_stream_idx {
        let stream = ictx
            .stream(idx)
            .ok_or_else(|| "Flux audio introuvable".to_owned())?;
        let dec = codec::context::Context::from_parameters(stream.parameters())
            .map_err(|e| format!("Paramètres audio : {e}"))?
            .decoder()
            .audio()
            .map_err(|e| format!("Décodeur audio : {e}"))?;
        let src_layout = if dec.channel_layout().bits() == 0 {
            ChannelLayout::default(i32::from(dec.channels().max(1)))
        } else {
            dec.channel_layout()
        };
        let resampler = resampling::Context::get(
            dec.format(),
            src_layout,
            dec.rate().max(8_000),
            Sample::F32(SampleType::Packed),
            ChannelLayout::STEREO,
            48_000,
        )
        .map_err(|e| format!("Resampler audio : {e}"))?;
        Some((dec, idx, resampler))
    } else {
        None
    };

    let mut playback_origin = Instant::now();
    let mut first_video_pts_s: Option<f64> = None;
    let mut decoded_v = frame::Video::empty();
    let mut rgba_v = frame::Video::empty();
    let mut decoded_a = frame::Audio::empty();
    let mut pcm_scratch = Vec::<f32>::with_capacity(4096);

    'outer: while !stop_flag.load(Ordering::Relaxed) {
        if restart_flag.swap(false, Ordering::AcqRel) && ictx.seek(0, ..).is_ok() {
            if let Some((dec, _)) = v_dec.as_mut() {
                dec.flush();
            }
            if let Some((dec, _, _)) = audio_ctx.as_mut() {
                dec.flush();
            }
            first_video_pts_s = None;
            playback_origin = Instant::now();
        }

        if !playing.load(Ordering::Relaxed) {
            // Rebase clock on resume so video does not fast-forward after pause.
            let was_paused_at = Instant::now();
            while !playing.load(Ordering::Relaxed)
                && !stop_flag.load(Ordering::Relaxed)
                && !restart_flag.load(Ordering::Relaxed)
            {
                thread::sleep(Duration::from_millis(20));
            }
            playback_origin += was_paused_at.elapsed();
            continue;
        }

        let next_packet = ictx.packets().next();
        match next_packet {
            Some((stream, packet)) => {
                let s_idx = stream.index();
                if let Some((dec, v_idx)) = v_dec.as_mut()
                    && s_idx == *v_idx
                {
                    if dec.send_packet(&packet).is_ok() {
                        while dec.receive_frame(&mut decoded_v).is_ok() {
                            if stop_flag.load(Ordering::Relaxed) {
                                break 'outer;
                            }
                            let w = decoded_v.width();
                            let h = decoded_v.height();
                            let src_fmt = decoded_v.format();
                            if w == 0 || h == 0 {
                                continue;
                            }

                            let needs_new_scaler = !matches!(
                                scaler,
                                Some((_, sw, sh, fmt)) if sw == w && sh == h && fmt == src_fmt
                            );
                            if needs_new_scaler {
                                match scaling::Context::get(
                                    src_fmt,
                                    w,
                                    h,
                                    Pixel::RGBA,
                                    w,
                                    h,
                                    scaling::Flags::BILINEAR,
                                ) {
                                    Ok(ctx) => scaler = Some((ctx, w, h, src_fmt)),
                                    Err(err) => {
                                        warn!(error = %err, "media scaler creation failed");
                                        continue;
                                    }
                                }
                            }

                            if let Some((ref mut sws, _, _, _)) = scaler
                                && sws.run(&decoded_v, &mut rgba_v).is_ok()
                            {
                                let pts_s = decoded_v.pts().map_or(0.0, |p| (p as f64) * v_tb);
                                let base = *first_video_pts_s.get_or_insert(pts_s);
                                let target_elapsed_s = (pts_s - base).max(0.0);

                                while !stop_flag.load(Ordering::Relaxed)
                                    && playing.load(Ordering::Relaxed)
                                    && !restart_flag.load(Ordering::Relaxed)
                                {
                                    let elapsed_s = playback_origin.elapsed().as_secs_f64();
                                    if elapsed_s + 0.002 >= target_elapsed_s {
                                        break;
                                    }
                                    let wait = (target_elapsed_s - elapsed_s).min(0.02);
                                    thread::sleep(Duration::from_secs_f64(wait));
                                }

                                let row_bytes = (w as usize) * 4;
                                let src_stride = rgba_v.stride(0);
                                let src_data = rgba_v.data(0);
                                let mut out_buf = mailbox.take_scratch(row_bytes * (h as usize));
                                for row in 0..(h as usize) {
                                    let s_off = row * src_stride;
                                    let d_off = row * row_bytes;
                                    if s_off + row_bytes <= src_data.len()
                                        && d_off + row_bytes <= out_buf.len()
                                    {
                                        out_buf[d_off..d_off + row_bytes]
                                            .copy_from_slice(&src_data[s_off..s_off + row_bytes]);
                                    }
                                }
                                mailbox.publish(VideoFrame {
                                    width: w,
                                    height: h,
                                    stride_bytes: (w * 4),
                                    format: PixelFormat::Rgba8,
                                    timestamp_ns: (target_elapsed_s * 1_000_000_000.0) as u64,
                                    data: out_buf,
                                });
                            }
                        }
                    }
                } else if let Some((dec, a_idx, resampler)) = audio_ctx.as_mut()
                    && s_idx == *a_idx
                    && dec.send_packet(&packet).is_ok()
                {
                    while dec.receive_frame(&mut decoded_a).is_ok() {
                        let mut out_a = frame::Audio::empty();
                        if resampler.run(&decoded_a, &mut out_a).is_ok() {
                            let sample_count = out_a.samples() * 2;
                            let byte_len = sample_count * 4;
                            let bytes = out_a.data(0);
                            if byte_len <= bytes.len() {
                                pcm_scratch.clear();
                                for chunk in bytes[..byte_len].as_chunks::<4>().0 {
                                    pcm_scratch.push(f32::from_ne_bytes(*chunk));
                                }
                                // Push with brief wait if ring is temporarily full so A/V stays paced.
                                let mut offset = 0usize;
                                while offset < pcm_scratch.len()
                                    && !stop_flag.load(Ordering::Relaxed)
                                    && !restart_flag.load(Ordering::Relaxed)
                                {
                                    let pushed = audio_prod.push_slice(&pcm_scratch[offset..]);
                                    offset += pushed;
                                    if offset < pcm_scratch.len() {
                                        if video_stream_idx.is_none() {
                                            thread::sleep(Duration::from_millis(5));
                                        } else {
                                            // Avoid stalling video frame decode if audio ring overflows slightly.
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            None => {
                // End of file reached.
                if looping.load(Ordering::Relaxed) {
                    debug!(path = %path.display(), "looping media file");
                    if ictx.seek(0, ..).is_ok() {
                        if let Some((dec, _)) = v_dec.as_mut() {
                            dec.flush();
                        }
                        if let Some((dec, _, _)) = audio_ctx.as_mut() {
                            dec.flush();
                        }
                        first_video_pts_s = None;
                        playback_origin = Instant::now();
                        continue;
                    }
                }
                playing.store(false, Ordering::Relaxed);
                // Keep thread alive so Restart / Play works later.
                thread::sleep(Duration::from_millis(20));
            }
        }
    }

    Ok(())
}
