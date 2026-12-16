//! Integration tests for `vexs-core`.

use std::path::PathBuf;

use vexs_core::{
    AudioChannelConfig, AudioSourceKind, CanvasConfig, CanvasRect, CommandHistory, CoreError,
    CropRect, EncodingPreset, MAX_HISTORY_LEN, MacroAction, MacroSequence, MacroTrigger,
    RecordingContainer, ReplayBufferConfig, Result, SceneId, SceneItem, ScreenCaptureTarget,
    SlideDirection, SourceId, SourceKind, StreamProtocol, StudioProject, Transform2D,
    TransitionConfig, TransitionEasing, TransitionKind, UiMode, VideoEncoderPreference,
    VideoFilter,
};

#[test]
fn toml_roundtrip_preserves_project_state() -> Result<()> {
    let mut project = StudioProject::new("Stream Layout");
    project.canvas = CanvasConfig {
        width: 2560,
        height: 1440,
        fps_num: 60,
        fps_den: 1,
        background_color: [0.1, 0.1, 0.15, 1.0],
    };
    project.transition.kind = TransitionKind::Cut;
    project.transition.duration_ms = 0;

    let overlay_id = SourceId::from_u128(42);
    let mut overlay = SceneItem::new(
        "Overlay PNG",
        SourceKind::Image {
            path: PathBuf::from("assets/overlay.png"),
        },
    );
    overlay.id = overlay_id;
    overlay.transform = Transform2D {
        position: [120.0, 80.0],
        scale: [0.75, 0.75],
        rotation_deg: 15.0,
        crop: CropRect {
            left: 0.05,
            top: 0.1,
            right: 0.05,
            bottom: 0.0,
        },
        opacity: 0.85,
        flip_x: true,
        flip_y: false,
    };

    let bg_color = SceneItem::new(
        "Backdrop",
        SourceKind::Color {
            rgba: [0.2, 0.3, 0.8, 1.0],
        },
    );

    if let Some(scene) = project.active_scene_mut() {
        scene.add_item(bg_color);
        scene.add_item(overlay);
    }

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);
    Ok(())
}

#[test]
fn file_save_and_load_roundtrip() -> Result<()> {
    let project = StudioProject::new("Disk Persistence Test");
    let mut path = std::env::temp_dir();
    path.push(format!("vexs_core_test_{}.toml", SourceId::new()));

    project.save_to_file(&path)?;
    let loaded = StudioProject::load_from_file(&path)?;
    let _ = std::fs::remove_file(&path);

    assert_eq!(project, loaded);
    Ok(())
}

#[test]
fn scene_and_item_management() -> Result<()> {
    let mut project = StudioProject::new("Scenes Test");
    let first_id = project.scenes[0].id;

    // Cannot delete the last remaining scene.
    let err = project.remove_scene(first_id);
    assert!(matches!(err, Err(CoreError::CannotRemoveLastScene(id)) if id == first_id));

    let second_id = project.add_scene("BRB");
    project.set_active_scene(second_id)?;
    assert_eq!(project.active_scene_id, Some(second_id));

    let unknown_id = SceneId::from_u128(9999);
    assert!(matches!(
        project.set_active_scene(unknown_id),
        Err(CoreError::SceneNotFound(id)) if id == unknown_id
    ));

    let removed = project.remove_scene(second_id)?;
    assert_eq!(removed.id, second_id);
    assert_eq!(project.active_scene_id, Some(first_id));

    // Item z-ordering.
    let item_a = SceneItem::new(
        "A",
        SourceKind::Color {
            rgba: [1.0, 0.0, 0.0, 1.0],
        },
    );
    let id_a = item_a.id;
    let item_b = SceneItem::new(
        "B",
        SourceKind::Color {
            rgba: [0.0, 1.0, 0.0, 1.0],
        },
    );
    let id_b = item_b.id;

    if let Some(scene) = project.active_scene_mut() {
        scene.add_item(item_a);
        scene.add_item(item_b);
        assert!(scene.move_item_forward(id_a)?);
        assert!(!scene.move_item_forward(id_a)?);
        assert_eq!(scene.items[0].id, id_b);
        assert_eq!(scene.items[1].id, id_a);
        assert!(scene.move_item_backward(id_a)?);
        assert_eq!(scene.items[0].id, id_a);
        let removed_item = scene.remove_item(id_b)?;
        assert_eq!(removed_item.id, id_b);
    }
    Ok(())
}

#[test]
fn validation_rejects_invalid_configs() {
    let mut bad_canvas = StudioProject::default();
    bad_canvas.canvas.width = 0;
    assert!(matches!(
        bad_canvas.validate(),
        Err(CoreError::InvalidCanvas(_))
    ));

    let mut bad_crop = StudioProject::default();
    let mut item = SceneItem::new(
        "BadCrop",
        SourceKind::Color {
            rgba: [1.0, 1.0, 1.0, 1.0],
        },
    );
    item.transform.crop = CropRect {
        left: 0.6,
        top: 0.0,
        right: 0.4,
        bottom: 0.0,
    };
    bad_crop.scenes[0].add_item(item);
    assert!(matches!(
        bad_crop.validate(),
        Err(CoreError::InvalidTransform(_))
    ));

    let mut bad_scale = StudioProject::default();
    let mut item2 = SceneItem::new(
        "BadScale",
        SourceKind::Color {
            rgba: [1.0, 1.0, 1.0, 1.0],
        },
    );
    item2.transform.scale = [0.0, 1.0];
    bad_scale.scenes[0].add_item(item2);
    assert!(matches!(
        bad_scale.validate(),
        Err(CoreError::InvalidTransform(_))
    ));
}

#[test]
fn transform_rect_and_fit_math() {
    let mut tf = Transform2D {
        crop: CropRect {
            left: 0.25,
            top: 0.0,
            right: 0.25,
            bottom: 0.5,
        },
        ..Transform2D::default()
    };

    // Natural 1000x400 with 50% horizontal visible and 50% vertical visible -> 500x200 at scale 1.
    let rect = tf.canvas_rect([1000.0, 400.0]);
    assert_eq!(rect, CanvasRect::new(0.0, 0.0, 500.0, 200.0));

    tf.set_canvas_rect([1000.0, 400.0], CanvasRect::new(100.0, 50.0, 1000.0, 400.0));
    assert!((tf.scale[0] - 2.0).abs() < 1e-5);
    assert!((tf.scale[1] - 2.0).abs() < 1e-5);
    assert_eq!(tf.position, [100.0, 50.0]);

    let mut fit_tf = Transform2D::default();
    fit_tf.fit_to_canvas([800.0, 400.0], [1920.0, 1080.0]);
    let fitted = fit_tf.canvas_rect([800.0, 400.0]);
    assert!((fitted.width - 1920.0).abs() < 1e-3);
    assert!((fitted.height - 960.0).abs() < 1e-3);
    assert!((fitted.y - 60.0).abs() < 1e-3);
}

#[test]
fn video_capture_sources_toml_roundtrip_and_validation() -> Result<()> {
    let mut project = StudioProject::new("Video Sources");
    let screen = SceneItem::new(
        "Display 1",
        SourceKind::ScreenCapture {
            restore_token: Some("tok-abc-123".to_owned()),
            show_cursor: true,
            target: ScreenCaptureTarget::Monitor,
        },
    );
    let webcam = SceneItem::new(
        "Logitech C920",
        SourceKind::Webcam {
            device_index: 0,
            device_name: "C920 HD Pro Webcam".to_owned(),
            preferred_width: 1280,
            preferred_height: 720,
            preferred_fps: 30,
        },
    );
    if let Some(scene) = project.active_scene_mut() {
        scene.add_item(screen);
        scene.add_item(webcam);
    }

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);

    let bad_webcam = SceneItem::new(
        "Bad Webcam",
        SourceKind::Webcam {
            device_index: 0,
            device_name: "Broken".to_owned(),
            preferred_width: 0,
            preferred_height: 720,
            preferred_fps: 30,
        },
    );
    assert!(matches!(
        bad_webcam.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn audio_sources_and_recording_config_roundtrip() -> Result<()> {
    let mut project = StudioProject::new("Audio & Recording");
    project.audio.channels.push(AudioChannelConfig::with_source(
        "Firefox",
        AudioSourceKind::Application {
            target_app: "Firefox".to_owned(),
        },
    ));
    project.recording.container = RecordingContainer::Mp4;
    project.recording.encoder_preference = VideoEncoderPreference::Nvenc;
    project.recording.video_bitrate_kbps = 12_000;

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);

    project.recording.video_bitrate_kbps = 0;
    assert!(matches!(
        project.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn replay_and_stream_config_validation_and_roundtrip() -> Result<()> {
    let mut project = StudioProject::new("Live Stream");
    project.replay = ReplayBufferConfig {
        duration_secs: 120,
        save_hotkey: "Ctrl+Shift+S".to_owned(),
    };
    project.streaming.protocol = StreamProtocol::Srt;
    project.streaming.server_url = "srt://ingest.example.com:9000".to_owned();
    project.streaming.stream_key = "secret-key".to_owned();

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);

    project.replay.duration_secs = 10;
    assert!(matches!(
        project.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    project.replay.duration_secs = 301;
    assert!(matches!(
        project.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn text_and_frame_sources_roundtrip_and_validation() -> Result<()> {
    let mut project = StudioProject::new("Overlays");
    let frame_item = SceneItem::new(
        "Cadre Webcam",
        SourceKind::Frame {
            rgba: [0.22, 0.74, 0.97, 1.0],
            size: [480, 270],
            border_thickness: 6.0,
            corner_radius: 12.0,
        },
    );
    let text_item = SceneItem::new(
        "Compteur",
        SourceKind::Text {
            text: "Score: 42".to_owned(),
            font_size: 54.0,
            color: [1.0, 0.95, 0.2, 1.0],
            drop_shadow: true,
            shadow_color: [0.0, 0.0, 0.0, 0.8],
            monospace: true,
            read_from_file: true,
            file_path: Some(PathBuf::from("/tmp/counter.txt")),
        },
    );
    project.scenes[0].add_item(frame_item);
    project.scenes[0].add_item(text_item);

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);

    let mut bad_frame = project.clone();
    bad_frame.scenes[0].items[0].kind = SourceKind::Frame {
        rgba: [1.0; 4],
        size: [0, 100],
        border_thickness: 4.0,
        corner_radius: 0.0,
    };
    assert!(matches!(
        bad_frame.validate(),
        Err(CoreError::InvalidConfig(_))
    ));

    let mut bad_text = project;
    bad_text.scenes[0].items[1].kind = SourceKind::Text {
        text: "Bad".to_owned(),
        font_size: 2.0,
        color: [1.0; 4],
        drop_shadow: false,
        shadow_color: [0.0; 4],
        monospace: false,
        read_from_file: false,
        file_path: None,
    };
    assert!(matches!(
        bad_text.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn encoding_presets_and_center_transform() {
    let mut project = StudioProject::new("Presets");
    project.apply_encoding_preset(EncodingPreset::DiscordClip720p60);
    assert_eq!(project.canvas.width, 1280);
    assert_eq!(project.canvas.height, 720);
    assert_eq!(project.recording.video_bitrate_kbps, 4_500);
    assert_eq!(project.recording.container, RecordingContainer::Mp4);

    project.apply_encoding_preset(EncodingPreset::Streaming1080p60);
    assert_eq!(project.canvas.width, 1920);
    assert_eq!(project.canvas.height, 1080);
    assert_eq!(project.streaming.video_bitrate_kbps, 6_000);

    project.apply_encoding_preset(EncodingPreset::HighQualityRecording);
    assert_eq!(project.recording.video_bitrate_kbps, 18_000);
    assert_eq!(project.recording.container, RecordingContainer::Mkv);

    let mut tf = Transform2D::default();
    tf.center_in_canvas([200.0, 100.0], [1920.0, 1080.0]);
    assert!((tf.position[0] - 860.0).abs() < 1e-4);
    assert!((tf.position[1] - 490.0).abs() < 1e-4);
}

#[test]
fn nested_scene_cycle_detection_and_media_file_roundtrip() -> Result<()> {
    let mut project = StudioProject::new("Nested");
    let scene_a = project.scenes[0].id;
    let scene_b = project.add_scene("Overlay Scene");

    // Adding scene_b inside scene_a is valid.
    assert!(!project.would_create_scene_cycle(scene_a, scene_b));
    let nested_item = SceneItem::new("Overlay", SourceKind::NestedScene { scene_id: scene_b });
    project.scenes[0].add_item(nested_item);

    // Adding scene_a inside scene_b would create A -> B -> A cycle.
    assert!(project.would_create_scene_cycle(scene_b, scene_a));
    assert!(project.would_create_scene_cycle(scene_a, scene_a));
    assert!(!project.has_nested_scene_cycle());

    let media_item = SceneItem::new(
        "Intro WebM",
        SourceKind::MediaFile {
            path: PathBuf::from("/tmp/intro.webm"),
            looping: true,
            playing: true,
        },
    );
    project.scenes[1].add_item(media_item);

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);

    // Injecting cycle directly must be rejected by validate().
    project.scenes[1].add_item(SceneItem::new(
        "Cycle",
        SourceKind::NestedScene { scene_id: scene_a },
    ));
    assert!(project.has_nested_scene_cycle());
    assert!(matches!(
        project.validate(),
        Err(CoreError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn command_history_bounds_undo_redo_and_groups_manage_children() -> Result<()> {
    let mut project = StudioProject::new("Undo Test");
    project.ui_mode = UiMode::Simple;
    let mut history = CommandHistory::new();

    for step in 0..(MAX_HISTORY_LEN + 10) {
        let before = project.clone();
        project.name = format!("Step {step}");
        history.record(format!("Renommer {step}"), before);
    }
    assert_eq!(history.undo_len(), MAX_HISTORY_LEN);
    assert!(history.can_undo());
    assert!(!history.can_redo());

    let undone = history.undo(&mut project);
    assert!(undone.is_some());
    assert!(history.can_redo());
    assert_eq!(project.name, format!("Step {}", MAX_HISTORY_LEN + 8));

    let redone = history.redo(&mut project);
    assert!(redone.is_some());
    assert_eq!(project.name, format!("Step {}", MAX_HISTORY_LEN + 9));

    // Grouping & ungrouping sources.
    let c1 = SceneItem::new("BG", SourceKind::Color { rgba: [0.1; 4] });
    let id1 = c1.id;
    let scene = project
        .active_scene_mut()
        .ok_or(CoreError::SceneNotFound(SceneId::from_u128(0)))?;
    scene.add_item(c1);
    let gid = scene.create_group("Dossier", &[id1]);
    assert!(
        scene.is_effectively_visible(scene.find_item(id1).ok_or(CoreError::SourceNotFound(id1))?)
    );

    if let Some(group) = scene.find_item_mut(gid) {
        group.visible = false;
        group.locked = true;
    }
    let child = scene.find_item(id1).ok_or(CoreError::SourceNotFound(id1))?;
    assert!(!scene.is_effectively_visible(child));
    assert!(scene.is_effectively_locked(child));

    scene.ungroup(gid)?;
    let child_after = scene.find_item(id1).ok_or(CoreError::SourceNotFound(id1))?;
    assert!(child_after.group_id.is_none());
    assert!(project.validate().is_ok());
    Ok(())
}

#[test]
fn transitions_easing_scene_filters_and_macros_roundtrip() -> Result<()> {
    let mut project = StudioProject::new("Jalon 10");
    let s1_id = project.scenes[0].id;
    let s2_id = project.add_scene("Gaming");

    let bg = SceneItem::new(
        "BG",
        SourceKind::Color {
            rgba: [0.1, 0.2, 0.3, 1.0],
        },
    );
    let bg_id = bg.id;
    project.scenes[0].add_item(bg);
    project.scenes[0]
        .filters
        .push(VideoFilter::rounded_mask(16.0));
    project.scenes[0].filters.push(VideoFilter::CustomShader {
        enabled: true,
        shader_path: Some("/tmp/vignette.wgsl".into()),
        intensity: 1.5,
        angle_deg: 45.0,
        color: [0.2, 0.8, 0.6, 1.0],
    });

    project.transition = TransitionConfig {
        kind: TransitionKind::Wipe {
            angle_deg: 45.0,
            softness: 0.12,
        },
        duration_ms: 450,
        easing: TransitionEasing::CubicBezier {
            x1: 0.25,
            y1: 0.1,
            x2: 0.25,
            y2: 1.0,
        },
        intensity: 1.25,
        angle_deg: 45.0,
        color: [0.1, 0.9, 0.5, 1.0],
    };

    assert!((TransitionEasing::Linear.evaluate(0.37) - 0.37).abs() < 1e-5);
    assert!((TransitionEasing::EaseInOut.evaluate(0.5) - 0.5).abs() < 1e-5);
    let bz = project.transition.easing.evaluate(0.5);
    assert!(bz > 0.5 && bz <= 1.25);

    let _ = SlideDirection::ALL;
    project.macros.push(MacroSequence {
        id: Default::default(),
        name: "Intro Burst".to_owned(),
        enabled: true,
        trigger: MacroTrigger::OnSceneEnter { scene_id: s1_id },
        actions: vec![
            MacroAction::SetSourceVisibility {
                scene_id: s1_id,
                source_id: bg_id,
                visible: false,
            },
            MacroAction::DelayMs { duration_ms: 500 },
            MacroAction::SwitchScene { scene_id: s2_id },
            MacroAction::TriggerReplaySave,
        ],
    });

    let toml_text = project.to_toml_string()?;
    let decoded = StudioProject::from_toml_str(&toml_text)?;
    assert_eq!(project, decoded);
    decoded.validate()?;
    Ok(())
}
