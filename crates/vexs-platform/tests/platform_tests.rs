//! Unit tests for `vexs-platform` lock-free primitives and OS-independent traits.

use ringbuf::traits::Producer;
use vexs_platform::{
    LatestFrameMailbox, PixelFormat, VideoFrame, create_audio_ring_buffer, default_tray_icon_rgba,
    drain_ring_samples,
};

#[test]
fn mailbox_keeps_only_latest_frame_and_recycles_buffers() {
    let mailbox = LatestFrameMailbox::new();
    assert!(mailbox.try_take().is_none());

    let buf1 = mailbox.take_scratch(16);
    assert_eq!(buf1.len(), 16);
    mailbox.publish(VideoFrame {
        width: 2,
        height: 2,
        stride_bytes: 8,
        format: PixelFormat::Bgrx8,
        timestamp_ns: 100,
        data: buf1,
    });

    let buf2 = mailbox.take_scratch(16);
    mailbox.publish(VideoFrame {
        width: 2,
        height: 2,
        stride_bytes: 8,
        format: PixelFormat::Rgba8,
        timestamp_ns: 200,
        data: buf2,
    });

    let latest = mailbox.try_take();
    assert!(latest.is_some());
    if let Some(mut frame) = latest {
        assert_eq!(frame.timestamp_ns, 200);
        assert_eq!(frame.format, PixelFormat::Rgba8);
        frame.data[0] = 0xAB;
        mailbox.recycle(frame.data);
    }
    assert!(mailbox.try_take().is_none());

    // Steady-state buffer reuse preserves buffer length without redundant memset(0).
    let reused = mailbox.take_scratch(16);
    assert_eq!(reused.len(), 16);
    assert_eq!(reused[0], 0xAB);
}

#[test]
fn audio_ring_buffer_transfers_samples_lock_free() {
    let (mut prod, mut cons) = create_audio_ring_buffer(64);
    let input = [0.25_f32, -0.5, 0.75, -1.0];
    let pushed = prod.push_slice(&input);
    assert_eq!(pushed, 4);

    let mut out = [0.0_f32; 8];
    let popped = drain_ring_samples(&mut cons, &mut out);
    assert_eq!(popped, 4);
    assert_eq!(&out[..4], &input);
}

#[test]
fn pixel_format_flags_match_expected_semantics() {
    assert!(PixelFormat::Bgrx8.is_opaque_x());
    assert!(PixelFormat::Bgrx8.is_bgra());
    assert!(PixelFormat::Rgbx8.is_opaque_x());
    assert!(!PixelFormat::Rgbx8.is_bgra());
    assert!(!PixelFormat::Bgra8.is_opaque_x());
    assert!(PixelFormat::Bgra8.is_bgra());
    assert!(!PixelFormat::Rgba8.is_opaque_x());
    assert!(!PixelFormat::Rgba8.is_bgra());
}

#[test]
fn tray_icon_generator_produces_valid_rgba_badge() {
    let rgba = default_tray_icon_rgba(32);
    assert_eq!(rgba.len(), 32 * 32 * 4);
    let center = (16 * 32 + 16) * 4;
    assert_eq!(rgba[center + 3], 255);
    assert_eq!(rgba[3], 0);
}
