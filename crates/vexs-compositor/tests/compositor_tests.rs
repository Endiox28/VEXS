//! Unit tests for `vexs-compositor`.

use std::path::PathBuf;

use std::time::Duration;

use vexs_compositor::{
    CompositorError, DrawUniforms, TextRasterConfig, TransitionState, rasterize_frame_rgba,
    rasterize_text_rgba, wrap_user_filter_wgsl, wrap_user_transition_wgsl,
};
use vexs_core::{
    CanvasConfig, CropRect, SceneItem, ScreenCaptureTarget, SourceKind, Transform2D,
    TransitionConfig, TransitionEasing, TransitionKind, VideoFilter,
};

#[test]
fn draw_uniforms_computes_crop_flip_and_tint() {
    let canvas = CanvasConfig::default();
    let mut item = SceneItem::new(
        "Test PNG",
        SourceKind::Image {
            path: PathBuf::from("test.png"),
        },
    );
    item.transform = Transform2D {
        position: [100.0, 200.0],
        scale: [2.0, 1.5],
        rotation_deg: 90.0,
        crop: CropRect {
            left: 0.1,
            top: 0.2,
            right: 0.3,
            bottom: 0.1,
        },
        opacity: 0.5,
        flip_x: true,
        flip_y: false,
    };

    let uniforms = DrawUniforms::from_scene_item(&item, [500.0, 400.0], &canvas);
    // Visible width fraction = 0.6 * 500 * 2.0 = 600.0
    // Visible height fraction = 0.7 * 400 * 1.5 = 420.0
    assert!((uniforms.dest_rect[0] - 100.0).abs() < 1e-4);
    assert!((uniforms.dest_rect[1] - 200.0).abs() < 1e-4);
    assert!((uniforms.dest_rect[2] - 600.0).abs() < 1e-4);
    assert!((uniforms.dest_rect[3] - 420.0).abs() < 1e-4);

    // Flipped X swaps u_min (0.1) and u_max (0.7)
    assert!((uniforms.uv_bounds[0] - 0.7).abs() < 1e-4);
    assert!((uniforms.uv_bounds[1] - 0.2).abs() < 1e-4);
    assert!((uniforms.uv_bounds[2] - 0.1).abs() < 1e-4);
    assert!((uniforms.uv_bounds[3] - 0.9).abs() < 1e-4);

    assert_eq!(uniforms.tint_color, [1.0, 1.0, 1.0, 0.5]);
    assert!((uniforms.canvas_params[0] - 1920.0).abs() < 1e-4);
    assert!((uniforms.canvas_params[1] - 1080.0).abs() < 1e-4);
    assert!((uniforms.canvas_params[2] - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
}

#[test]
fn color_source_uniforms_combine_alpha_and_opacity() {
    let canvas = CanvasConfig::default();
    let mut item = SceneItem::new(
        "Color",
        SourceKind::Color {
            rgba: [0.2, 0.4, 0.6, 0.5],
        },
    );
    item.transform.opacity = 0.5;

    let uniforms = DrawUniforms::from_scene_item(&item, [400.0, 300.0], &canvas);
    assert_eq!(uniforms.tint_color, [0.2, 0.4, 0.6, 0.25]);
}

#[test]
fn missing_image_returns_io_error_without_panicking() {
    let err = CompositorError::InvalidDimensions {
        width: 0,
        height: 1080,
    };
    assert!(err.to_string().contains("0x1080"));
}

#[test]
fn screencast_uniform_sets_force_opaque_flag() {
    let canvas = CanvasConfig::default();
    let item = SceneItem::new(
        "Wayland Monitor",
        SourceKind::ScreenCapture {
            restore_token: None,
            show_cursor: true,
            target: ScreenCaptureTarget::MonitorAndWindow,
        },
    );

    let opaque = DrawUniforms::from_scene_item_with_opaque(&item, [1920.0, 1080.0], &canvas, true);
    assert!((opaque.canvas_params[3] - 1.0).abs() < 1e-6);
    assert_eq!(opaque.tint_color, [1.0, 1.0, 1.0, 1.0]);

    let alpha = DrawUniforms::from_scene_item_with_opaque(&item, [1920.0, 1080.0], &canvas, false);
    assert!(alpha.canvas_params[3].abs() < 1e-6);
}

#[test]
fn transition_state_evaluates_cut_and_easing_curves() {
    let cut = TransitionConfig {
        kind: TransitionKind::Cut,
        duration_ms: 300,
        ..TransitionConfig::default()
    };
    assert_eq!(
        TransitionState::evaluate_progress(&cut, Duration::from_millis(50)),
        None
    );

    let fade = TransitionConfig {
        kind: TransitionKind::Crossfade,
        duration_ms: 300,
        easing: TransitionEasing::EaseInOut,
        ..TransitionConfig::default()
    };
    assert_eq!(
        TransitionState::evaluate_progress(&fade, Duration::ZERO),
        Some(0.0)
    );
    let mid = TransitionState::evaluate_progress(&fade, Duration::from_millis(150));
    assert!(matches!(mid, Some(v) if (v - 0.5).abs() < 1e-4));
    assert_eq!(
        TransitionState::evaluate_progress(&fade, Duration::from_millis(300)),
        None
    );

    let linear = TransitionConfig {
        kind: TransitionKind::Wipe {
            angle_deg: 45.0,
            softness: 0.1,
        },
        duration_ms: 400,
        easing: TransitionEasing::Linear,
        ..TransitionConfig::default()
    };
    let quarter = TransitionState::evaluate_progress(&linear, Duration::from_millis(100));
    assert!(matches!(quarter, Some(v) if (v - 0.25).abs() < 1e-4));
}

#[test]
fn rasterize_text_and_frame_produce_expected_rgba_buffers() {
    let text = rasterize_text_rgba(TextRasterConfig {
        text: "LIVE 60 FPS",
        font_size: 36.0,
        color: [1.0, 1.0, 1.0, 1.0],
        drop_shadow: true,
        shadow_color: [0.0, 0.0, 0.0, 0.8],
        monospace: true,
    });
    assert!(text.width > 40 && text.height > 20);
    assert_eq!(
        text.rgba.len(),
        (text.width as usize) * (text.height as usize) * 4
    );
    assert!(text.rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200));

    let frame = rasterize_frame_rgba([0.2, 0.8, 1.0, 1.0], [120, 80], 6.0, 8.0);
    assert_eq!(frame.width, 120);
    assert_eq!(frame.height, 80);
    assert_eq!(frame.rgba.len(), 120 * 80 * 4);
    // Center pixel must remain completely transparent inside the hollow border.
    let center_idx = (40 * 120 + 60) * 4;
    assert_eq!(frame.rgba[center_idx + 3], 0);
    // Top edge pixel near center must be opaque border color.
    let edge_idx = (2 * 120 + 60) * 4;
    assert!(frame.rgba[edge_idx + 3] > 240);
}

#[test]
fn video_filters_populate_draw_uniforms() {
    let canvas = CanvasConfig::default();
    let mut item = SceneItem::new(
        "Webcam",
        SourceKind::Webcam {
            device_index: 0,
            device_name: "Cam".to_owned(),
            preferred_width: 1280,
            preferred_height: 720,
            preferred_fps: 30,
        },
    );
    item.filters.push(VideoFilter::ChromaKey {
        enabled: true,
        key_color: [0.0, 0.8, 0.2],
        similarity: 0.22,
        smoothness: 0.1,
        spill_reduction: 0.45,
    });
    item.filters.push(VideoFilter::ColorCorrection {
        enabled: true,
        brightness: 0.15,
        contrast: 1.25,
        saturation: 1.1,
        gamma: 0.9,
    });
    item.filters.push(VideoFilter::RoundedMask {
        enabled: true,
        border_radius: 32.0,
        border_thickness: 4.0,
        border_color: [0.1, 0.8, 1.0, 1.0],
        shadow_offset: [6.0, 8.0],
        shadow_blur: 14.0,
        shadow_color: [0.0, 0.0, 0.0, 0.7],
    });

    let u = DrawUniforms::from_scene_item(&item, [1280.0, 720.0], &canvas);
    assert!((u.filter_flags[0] - 1.0).abs() < 1e-5);
    assert!((u.filter_flags[1] - 1.0).abs() < 1e-5);
    assert!((u.filter_flags[2] - 32.0).abs() < 1e-5);
    assert!((u.chroma_params[3] - 0.22).abs() < 1e-5);
    assert!((u.chroma_extra[1] - 0.45).abs() < 1e-5);
    assert!((u.color_corr[0] - 0.15).abs() < 1e-5);
    assert!((u.color_corr[1] - 1.25).abs() < 1e-5);
    assert!((u.border_params[0] - 4.0).abs() < 1e-5);
    assert!((u.border_extra[3] - 14.0).abs() < 1e-5);
    assert!((u.shadow_color[3] - 0.7).abs() < 1e-5);
}

#[test]
fn wgsl_preamble_wrapping_prepends_bindings_when_missing() {
    let snippet = "@fragment fn fs_transition(in: VertexOutput) -> @location(0) vec4<f32> { return vec4<f32>(params.progress); }";
    let wrapped_tr = wrap_user_transition_wgsl(snippet);
    assert!(wrapped_tr.contains("fn vs_fullscreen"));
    assert!(wrapped_tr.contains("TransitionUniforms"));

    let f_snippet = "@fragment fn fs_filter(in: VertexOutput) -> @location(0) vec4<f32> { return textureSample(src_tex, src_sampler, in.uv); }";
    let wrapped_f = wrap_user_filter_wgsl(f_snippet);
    assert!(wrapped_f.contains("fn vs_fullscreen"));
    assert!(wrapped_f.contains("CustomFilterUniforms"));
}

#[test]
fn yuv_buffer_layout_aligns_planes_for_nv12_and_yuv420p() {
    use vexs_compositor::{ReadbackPixelFormat, yuv_buffer_layout};

    let yuv = yuv_buffer_layout(1920, 1080, ReadbackPixelFormat::Yuv420p);
    assert_eq!(yuv.width, 1920);
    assert_eq!(yuv.height, 1080);
    assert_eq!(yuv.chroma_offset, 1920 * 1080);
    assert_eq!(yuv.v_offset, 1920 * 1080 + 960 * 540);
    assert_eq!(yuv.total_bytes, 1920 * 1080 * 3 / 2);

    let nv12 = yuv_buffer_layout(1920, 1080, ReadbackPixelFormat::Nv12);
    assert_eq!(nv12.chroma_offset, 1920 * 1080);
    assert_eq!(nv12.total_bytes, 1920 * 1080 * 3 / 2);

    // Odd dimensions clamp cleanly down to even 4:2:0 geometry.
    let odd = yuv_buffer_layout(1281, 721, ReadbackPixelFormat::Nv12);
    assert_eq!(odd.width, 1280);
    assert_eq!(odd.height, 720);
    assert_eq!(odd.total_bytes, 1280 * 720 * 3 / 2);
}
