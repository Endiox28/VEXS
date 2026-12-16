//! Integration tests for `vexs-encoder` probing and synchronized MKV muxing.

use std::time::Duration;

use ringbuf::traits::Producer;
use vexs_core::{SourceId, StreamProtocol, VideoEncoderPreference};
use vexs_encoder::{
    ActiveVideoEncoder, BufferedPacket, EncodedVideoFormat, EncodedVideoInput, OutputSession,
    OutputSessionConfig, RecordingHandle, RecordingJobConfig, ReplayPacketBuffer, Result,
    build_stream_target, candidate_order, probe_encoders, probe_media_duration_secs,
    redacted_server_label, trim_media_lossless,
};
use vexs_platform::create_audio_ring_buffer;

#[test]
fn probe_detects_aac_and_h264_encoders() -> Result<()> {
    let caps = probe_encoders()?;
    assert!(caps.has_aac);
    assert!(
        caps.has_x264 || caps.has_nvenc || caps.has_hevc_nvenc || caps.has_mf || caps.has_vaapi
    );
    assert_eq!(ActiveVideoEncoder::HevcNvenc.ffmpeg_name(), "hevc_nvenc");
    assert_eq!(ActiveVideoEncoder::MediaFoundation.ffmpeg_name(), "h264_mf");
    assert!(
        candidate_order(VideoEncoderPreference::Auto).contains(&ActiveVideoEncoder::SoftwareX264)
    );
    Ok(())
}

#[test]
fn records_synchronized_video_and_audio_mkv() -> Result<()> {
    let mut output_path = std::env::temp_dir();
    output_path.push(format!("vexs_encoder_test_{}.mkv", SourceId::new()));

    let (mut audio_prod, audio_cons) = create_audio_ring_buffer(48_000 * 2);
    // Push 0.5 seconds of 440 Hz stereo sine wave.
    let mut pcm = Vec::with_capacity(48_000);
    for i in 0..24_000 {
        let t = (i as f32) / 48_000.0;
        let sample = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25;
        pcm.push(sample);
        pcm.push(sample);
    }
    let _ = audio_prod.push_slice(&pcm);

    let job = RecordingJobConfig {
        output_path: output_path.clone(),
        width: 320,
        height: 240,
        fps_num: 30,
        fps_den: 1,
        video_bitrate_kbps: 1000,
        audio_bitrate_kbps: 128,
        encoder_preference: VideoEncoderPreference::SoftwareX264,
    };

    let mut handle = RecordingHandle::start(job, audio_cons, Vec::new())?;
    for frame_idx in 0..10u64 {
        let mut rgba = vec![0u8; 320 * 240 * 4];
        for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
            px[0] = ((frame_idx * 25) % 255) as u8;
            px[1] = 120;
            px[2] = 200;
            px[3] = 255;
        }
        let pushed = handle.try_push_video_frame(EncodedVideoInput::rgba(
            320,
            240,
            frame_idx * 33_333_333,
            rgba,
        ));
        assert!(pushed);
        std::thread::sleep(Duration::from_millis(5));
    }

    handle.stop()?;

    let ictx = ffmpeg_next::format::input(&output_path)?;
    assert!(
        ictx.streams()
            .best(ffmpeg_next::media::Type::Video)
            .is_some()
    );
    assert!(
        ictx.streams()
            .best(ffmpeg_next::media::Type::Audio)
            .is_some()
    );

    let _ = std::fs::remove_file(&output_path);
    Ok(())
}

#[test]
fn stream_url_builder_formats_rtmp_and_srt_and_redacts_keys() -> Result<()> {
    let (rtmp_url, rtmp_fmt) = build_stream_target(
        StreamProtocol::Rtmp,
        "rtmp://live.twitch.tv/app",
        "live_secret",
    )?;
    assert_eq!(rtmp_url, "rtmp://live.twitch.tv/app/live_secret");
    assert_eq!(rtmp_fmt, "flv");

    let (srt_url, srt_fmt) = build_stream_target(
        StreamProtocol::Srt,
        "srt://ingest.example.com:9000",
        "my_stream",
    )?;
    assert_eq!(srt_url, "srt://ingest.example.com:9000?streamid=my_stream");
    assert_eq!(srt_fmt, "mpegts");
    assert_eq!(
        redacted_server_label(&srt_url),
        "srt://ingest.example.com:9000"
    );
    Ok(())
}

#[test]
fn replay_buffer_prunes_to_keyframe_and_writes_valid_mkv() -> Result<()> {
    let mut rb = ReplayPacketBuffer::new(Duration::from_secs(15));
    // Push 3 synthetic keyframe GOPs at t=0s, 10s, 20s (in 90k ticks).
    for (idx, sec) in [0_i64, 10, 20].into_iter().enumerate() {
        rb.push(BufferedPacket {
            packet: ffmpeg_next::Packet::copy(&[0, 0, 0, 1, 0x65]),
            is_video: true,
            is_key: true,
            pts_90k: sec * 90_000,
            dts_90k: sec * 90_000,
            raw_pts: sec * 90_000,
            raw_dts: sec * 90_000,
            byte_len: 5 + idx,
        });
        rb.push(BufferedPacket {
            packet: ffmpeg_next::Packet::copy(&[0, 0, 0, 1, 0x41]),
            is_video: true,
            is_key: false,
            pts_90k: (sec + 5) * 90_000,
            dts_90k: (sec + 5) * 90_000,
            raw_pts: (sec + 5) * 90_000,
            raw_dts: (sec + 5) * 90_000,
            byte_len: 5,
        });
    }
    // Newest is 25s, window is 15s -> min_keep = 10s -> keyframe at 0s pruned, 10s kept!
    assert!(rb.cached_duration_secs() >= 14.0 && rb.cached_duration_secs() <= 16.0);

    // End-to-end OutputSession test: encode real frames + save replay clip + record simultaneously.
    let (mut audio_prod, audio_cons) = create_audio_ring_buffer(48_000 * 2);
    let silence = vec![0.0_f32; 48_000];
    let _ = audio_prod.push_slice(&silence);

    let session = OutputSession::start(
        OutputSessionConfig {
            width: 320,
            height: 240,
            fps_num: 30,
            fps_den: 1,
            video_bitrate_kbps: 800,
            audio_bitrate_kbps: 128,
            encoder_preference: VideoEncoderPreference::SoftwareX264,
        },
        audio_cons,
    )?;

    session.set_replay_buffer(true, 15)?;

    let mut rec_path = std::env::temp_dir();
    rec_path.push(format!("vexs_session_rec_{}.mkv", SourceId::new()));
    session.start_recording(rec_path.clone(), 128, Vec::new())?;

    for idx in 0..20u64 {
        let rgba = vec![128u8; 320 * 240 * 4];
        let _ =
            session.try_push_video_frame(EncodedVideoInput::rgba(320, 240, idx * 33_333_333, rgba));
        std::thread::sleep(Duration::from_millis(8));
    }

    let mut replay_path = std::env::temp_dir();
    replay_path.push(format!("vexs_session_replay_{}.mkv", SourceId::new()));
    session.save_replay(replay_path.clone())?;
    // Allow background replay writer thread to finish writing trailer.
    std::thread::sleep(Duration::from_millis(200));

    let stopped_path = session.stop_recording()?;
    assert_eq!(stopped_path, rec_path);

    let rec_input = ffmpeg_next::format::input(&rec_path)?;
    assert!(
        rec_input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .is_some()
    );
    let replay_input = ffmpeg_next::format::input(&replay_path)?;
    assert!(
        replay_input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .is_some()
    );

    let _ = std::fs::remove_file(&rec_path);
    let _ = std::fs::remove_file(&replay_path);
    Ok(())
}

#[test]
fn chapter_markers_and_lossless_trim_work_on_mkv() -> Result<()> {
    let rec_path = std::env::temp_dir().join(format!("vexs_ch_src_{}.mkv", SourceId::new()));
    let trimmed_path = std::env::temp_dir().join(format!("vexs_ch_trim_{}.mkv", SourceId::new()));

    let (mut audio_prod, audio_cons) = create_audio_ring_buffer(48_000 * 4);
    let pcm = vec![0.05_f32; 48_000 * 2];
    let _ = audio_prod.push_slice(&pcm);

    let session = OutputSession::start(
        OutputSessionConfig {
            width: 128,
            height: 72,
            fps_num: 15,
            fps_den: 1,
            video_bitrate_kbps: 600,
            audio_bitrate_kbps: 96,
            encoder_preference: VideoEncoderPreference::SoftwareX264,
        },
        audio_cons,
    )?;

    session.start_recording(rec_path.clone(), 96, Vec::new())?;
    let ch1 = session.add_chapter_marker("Intro")?;
    assert_eq!(ch1.id, 1);

    let frame = vec![128u8; 128 * 72 * 4];
    for idx in 0..18u64 {
        let _ = session.try_push_video_frame(EncodedVideoInput::rgba(
            128,
            72,
            idx * 66_666_666,
            frame.clone(),
        ));
        if idx == 9 {
            let ch2 = session.add_chapter_marker("Moment clé")?;
            assert_eq!(ch2.id, 2);
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    session.stop_recording()?;

    let rec_input = ffmpeg_next::format::input(&rec_path)?;
    assert_eq!(rec_input.nb_chapters(), 2);

    let dur = probe_media_duration_secs(&rec_path)?;
    assert!(dur > 0.3, "expected positive probed duration, got {dur}");

    trim_media_lossless(&rec_path, &trimmed_path, 0.0, (dur * 0.8).max(0.2))?;
    let trimmed_input = ffmpeg_next::format::input(&trimmed_path)?;
    assert!(
        trimmed_input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .is_some()
    );

    let _ = std::fs::remove_file(&rec_path);
    let _ = std::fs::remove_file(&trimmed_path);
    Ok(())
}

#[test]
fn direct_yuv420p_and_buffer_recycling_work_without_swscale() -> Result<()> {
    let out_path = std::env::temp_dir().join(format!("vexs_yuv_direct_{}.mkv", SourceId::new()));
    let (mut audio_prod, audio_cons) = create_audio_ring_buffer(48_000 * 2);
    let pcm = vec![0.0_f32; 48_000];
    let _ = audio_prod.push_slice(&pcm);

    let session = OutputSession::start(
        OutputSessionConfig {
            width: 128,
            height: 72,
            fps_num: 30,
            fps_den: 1,
            video_bitrate_kbps: 600,
            audio_bitrate_kbps: 96,
            encoder_preference: VideoEncoderPreference::SoftwareX264,
        },
        audio_cons,
    )?;
    let sink = session.video_sink();
    assert!(sink.is_some());
    let Some(sink) = sink else {
        return Ok(());
    };
    session.start_recording(out_path.clone(), 96, Vec::new())?;

    let yuv_len = 128 * 72 * 3 / 2;
    let mut recycled_count = 0usize;
    for idx in 0..8u64 {
        let mut yuv = sink
            .try_recv_recycled_buffer()
            .unwrap_or_else(|| vec![128u8; yuv_len]);
        if yuv.len() != yuv_len {
            yuv.resize(yuv_len, 128);
        }
        let pushed = sink.try_push_video_frame(EncodedVideoInput {
            width: 128,
            height: 72,
            timestamp_ns: idx * 33_333_333,
            format: EncodedVideoFormat::Yuv420p,
            data: yuv,
        });
        assert!(pushed);
        std::thread::sleep(Duration::from_millis(12));
        while sink.try_recv_recycled_buffer().is_some() {
            recycled_count += 1;
        }
    }

    session.stop_recording()?;
    while sink.try_recv_recycled_buffer().is_some() {
        recycled_count += 1;
    }
    assert!(recycled_count > 0);
    let ictx = ffmpeg_next::format::input(&out_path)?;
    assert!(
        ictx.streams()
            .best(ffmpeg_next::media::Type::Video)
            .is_some()
    );
    let _ = std::fs::remove_file(&out_path);
    Ok(())
}
