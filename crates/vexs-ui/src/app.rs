//! Top-level `eframe::App` state and event handling for VEXS.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use eframe::egui;
use tracing::{error, warn};
use vexs_compositor::{Compositor, OUTPUT_TEXTURE_FORMAT, ReadbackFrame};
use vexs_core::{
    AudioChannelConfig, AudioSourceKind, CommandHistory, MacroAction, MacroId, MacroTrigger,
    SceneId, SceneItem, ScreenCaptureTarget, SourceId, SourceKind, StudioProject, TransitionConfig,
    TransitionKind, UiMode, VideoFilter,
};
use vexs_encoder::{
    OutputSession, OutputSessionConfig, SessionTelemetry, probe_media_duration_secs,
    trim_media_lossless,
};
use vexs_platform::{
    SystemTrayHandle, TrayAction, list_audio_sources, list_webcams, spawn_system_tray,
};

use crate::audio_manager::AudioManager;
use crate::canvas_view::{
    CanvasAction, CanvasDragState, show_canvas_preview, show_multiview_grid, show_program_monitor,
};
use crate::capture_manager::CaptureSnapshot;
use crate::hotkeys::HotkeyService;
use crate::logo::StudioLogo;
use crate::panels::{
    AudioPickerState, SettingsModalState, TrimModalState, UiAction, WebcamPickerState,
    build_image_item, configure_studio_style, show_about_modal, show_audio_picker_modal,
    show_bottom_dock, show_settings_modal, show_source_inspector, show_status_bar, show_top_bar,
    show_trim_modal, show_webcam_picker_modal,
};
use crate::render_worker::{RenderSceneSnapshot, RenderWorker, SourceSizeLookup};
use crate::studio_panels::{MacrosModalState, show_macros_modal};
use crate::websocket::{
    DEFAULT_WS_BIND_ADDR, StudioWsSnapshot, WsApiServer, WsCommandKind, WsSceneInfo,
};

struct PendingMacroRun {
    actions: Vec<MacroAction>,
    next_idx: usize,
    resume_at: Instant,
}

/// Main GUI application managing project state, decoupled GPU render clock, and user interactions.
pub struct VexsApp {
    project: StudioProject,
    render_worker: RenderWorker,
    size_lookup: SourceSizeLookup,
    capture_snapshot: CaptureSnapshot,
    audio_manager: AudioManager,
    hotkeys: HotkeyService,
    ws_server: WsApiServer,
    tray: Option<Box<dyn SystemTrayHandle>>,
    window_hidden: bool,
    last_autosave: Instant,
    output_session: Option<OutputSession>,
    canvas_gpu_texture: wgpu::Texture,
    canvas_texture_size: [u32; 2],
    canvas_texture_id: egui::TextureId,
    preview_gpu_texture: wgpu::Texture,
    preview_texture_size: [u32; 2],
    preview_texture_id: egui::TextureId,
    logo_texture: egui::TextureHandle,
    about_open: bool,
    multiview_textures: HashMap<SceneId, egui::TextureId>,
    multiview_gpu_textures: HashMap<SceneId, (wgpu::Texture, [u32; 2])>,
    studio_mode: bool,
    multiview_open: bool,
    program_scene_id: Option<SceneId>,
    selected_item_id: Option<SourceId>,
    drag_state: Option<CanvasDragState>,
    history: CommandHistory,
    drag_snapshot: Option<StudioProject>,
    inspector_snapshot: Option<StudioProject>,
    last_saved_clip: Option<PathBuf>,
    new_scene_name: String,
    status_message: Option<(String, bool)>,
    show_inspector: bool,
    pending_fit_ids: Vec<SourceId>,
    last_replay_duration_secs: u32,
    last_pushed_snapshot: Option<RenderSnapshotCache>,
    webcam_picker: WebcamPickerState,
    audio_picker: AudioPickerState,
    settings_modal: SettingsModalState,
    trim_modal: TrimModalState,
    macros_modal: MacrosModalState,
    discovered_shaders: Vec<PathBuf>,
    shader_errors: HashMap<PathBuf, String>,
    pending_macros: Vec<PendingMacroRun>,
}

#[derive(PartialEq)]
struct RenderSnapshotCache {
    canvas: vexs_core::CanvasConfig,
    scenes: Vec<vexs_core::Scene>,
    program_scene_id: Option<SceneId>,
    preview_scene_id: Option<SceneId>,
    multiview_open: bool,
    has_audio_channels: bool,
}

impl VexsApp {
    /// Initializes the `wgpu` compositor and registers its off-screen texture with `egui-wgpu`.
    pub fn new(cc: &eframe::CreationContext<'_>, logo: &StudioLogo) -> Result<Self> {
        configure_studio_style(&cc.egui_ctx);
        let logo_texture = logo.register_egui_texture(&cc.egui_ctx);

        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .context("eframe must be initialized with the wgpu backend")?;

        render_state.device.on_uncaptured_error(Arc::new(|err| {
            error!(error = %err, "wgpu UI device uncaptured error");
        }));

        let (comp_device, comp_queue) = pollster::block_on(render_state.adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vexs_compositor_device"),
                required_features: wgpu::Features::empty(),
                required_limits: render_state.adapter.limits(),
                ..Default::default()
            },
        ))
        .context("failed to create dedicated wgpu device for compositor")?;

        comp_device.on_uncaptured_error(Arc::new(|err| {
            error!(error = %err, "wgpu compositor device uncaptured error");
        }));

        let (project, restored_msg) = match StudioProject::load_default_session() {
            Ok(Some(restored)) => (restored, Some(("Session restaurée".to_owned(), false))),
            Ok(None) => (StudioProject::new("VEXS Project"), None),
            Err(err) => {
                warn!(error = %err, "failed to load auto-saved session.toml; starting fresh");
                (StudioProject::new("VEXS Project"), None)
            }
        };

        let compositor = Compositor::new(&comp_device, &comp_queue, &project.canvas)
            .context("failed to initialize GPU compositor")?;

        let ui_preview_size = [project.canvas.width.max(2), project.canvas.height.max(2)];
        let (canvas_gpu_texture, canvas_gpu_view) = create_ui_preview_texture(
            &render_state.device,
            "ui_program_preview",
            ui_preview_size[0],
            ui_preview_size[1],
        );
        let (preview_gpu_texture, preview_gpu_view) = create_ui_preview_texture(
            &render_state.device,
            "ui_studio_preview",
            ui_preview_size[0],
            ui_preview_size[1],
        );

        let canvas_texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            &canvas_gpu_view,
            wgpu::FilterMode::Linear,
        );
        let preview_texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            &preview_gpu_view,
            wgpu::FilterMode::Linear,
        );

        let audio_manager = AudioManager::start().context("failed to initialize audio mixer")?;
        let hotkeys = HotkeyService::new(&project.replay.save_hotkey);
        let wake_ctx = cc.egui_ctx.clone();
        let tray = match spawn_system_tray(
            Some(logo.to_tray_icon()),
            Some(Arc::new(move || wake_ctx.request_repaint())),
        ) {
            Ok(handle) => Some(handle),
            Err(err) => {
                warn!(error = %err, "system tray disabled on current desktop session");
                None
            }
        };
        let ws_wake_ctx = cc.egui_ctx.clone();
        let ws_server = WsApiServer::start(
            DEFAULT_WS_BIND_ADDR,
            Arc::new(move || ws_wake_ctx.request_repaint()),
        );
        let initial_replay_secs = project.replay.duration_secs;
        let hotkey_draft = project.replay.save_hotkey.clone();
        let initial_program_scene = project.active_scene_id;
        let initial_sizes = compositor.collect_natural_sizes(&project.scenes);
        let initial_snapshot = RenderSceneSnapshot {
            canvas: project.canvas,
            scenes: project.scenes.clone(),
            program_scene_id: initial_program_scene,
            preview_scene_id: None,
            multiview_open: false,
            has_audio_channels: !project.audio.channels.is_empty(),
        };
        let render_worker = RenderWorker::start(
            comp_device,
            comp_queue,
            cc.egui_ctx.clone(),
            initial_snapshot,
            compositor,
        );

        Ok(Self {
            project,
            render_worker,
            size_lookup: SourceSizeLookup::default(),
            capture_snapshot: CaptureSnapshot::default(),
            audio_manager,
            hotkeys,
            ws_server,
            tray,
            window_hidden: false,
            last_autosave: Instant::now(),
            output_session: None,
            canvas_gpu_texture,
            canvas_texture_size: ui_preview_size,
            canvas_texture_id,
            preview_gpu_texture,
            preview_texture_size: ui_preview_size,
            preview_texture_id,
            logo_texture,
            about_open: false,
            multiview_textures: HashMap::new(),
            multiview_gpu_textures: HashMap::new(),
            studio_mode: false,
            multiview_open: false,
            program_scene_id: initial_program_scene,
            selected_item_id: None,
            drag_state: None,
            history: CommandHistory::default(),
            drag_snapshot: None,
            inspector_snapshot: None,
            last_saved_clip: None,
            new_scene_name: String::new(),
            status_message: restored_msg,
            show_inspector: true,
            pending_fit_ids: Vec::new(),
            last_replay_duration_secs: initial_replay_secs,
            last_pushed_snapshot: None,
            webcam_picker: WebcamPickerState {
                resolution_preset: 1,
                fps: 30,
                ..WebcamPickerState::default()
            },
            audio_picker: AudioPickerState::default(),
            settings_modal: SettingsModalState {
                hotkey_draft,
                ..SettingsModalState::default()
            },
            trim_modal: TrimModalState::default(),
            macros_modal: MacrosModalState::default(),
            discovered_shaders: TransitionConfig::discover_custom_transition_shaders(),
            shader_errors: HashMap::new(),
            pending_macros: Vec::new(),
        })
        .map(|mut app| {
            let _ = &initial_sizes;
            app.push_render_snapshot_if_changed();
            app
        })
    }

    fn refresh_audio_sources(&mut self) {
        match list_audio_sources() {
            Ok(devices) => {
                self.audio_picker.devices = devices;
                self.audio_picker.error = None;
            }
            Err(err) => {
                self.audio_picker.devices.clear();
                self.audio_picker.error = Some(err.to_string());
            }
        }
    }

    fn ensure_output_session(&mut self, for_stream: bool) -> std::result::Result<(), String> {
        if self.output_session.is_some() {
            return Ok(());
        }

        let (mix_cons, _) = self
            .audio_manager
            .attach_recorder(&self.project.audio.channels, false)
            .map_err(|err| format!("Erreur audio sortie : {err}"))?;

        let (video_bitrate_kbps, audio_bitrate_kbps, encoder_preference) = if for_stream {
            (
                self.project.streaming.video_bitrate_kbps,
                self.project.streaming.audio_bitrate_kbps,
                self.project.streaming.encoder_preference,
            )
        } else {
            (
                self.project.recording.video_bitrate_kbps,
                self.project.recording.audio_bitrate_kbps,
                self.project.recording.encoder_preference,
            )
        };

        let cfg = OutputSessionConfig {
            width: self.project.canvas.width,
            height: self.project.canvas.height,
            fps_num: self.project.canvas.fps_num,
            fps_den: self.project.canvas.fps_den,
            video_bitrate_kbps,
            audio_bitrate_kbps,
            encoder_preference,
        };

        let session = OutputSession::start(cfg, mix_cons)
            .map_err(|err| format!("Impossible d'initialiser l'encodeur : {err}"))?;

        let fps = (self.project.canvas.fps_num as f64 / self.project.canvas.fps_den.max(1) as f64)
            .max(1.0);
        let now = Instant::now();
        let frame_interval = Duration::from_secs_f64(1.0 / fps);
        if let Some(sink) = session.video_sink() {
            self.render_worker.attach_output(sink, frame_interval, now);
        }
        self.output_session = Some(session);
        Ok(())
    }

    fn teardown_session_if_idle(&mut self) {
        let should_stop = self.output_session.as_ref().is_some_and(|session| {
            let tel = session.telemetry();
            !tel.record_active && !tel.stream_active && !tel.replay_active
        });
        if should_stop {
            self.render_worker.detach_output();
            if let Some(mut session) = self.output_session.take() {
                session.shutdown();
            }
            self.audio_manager
                .detach_recorder(&self.project.audio.channels);
        }
    }

    fn shutdown_all_outputs(&mut self) {
        self.render_worker.detach_output();
        if let Some(mut session) = self.output_session.take() {
            session.shutdown();
        }
        self.audio_manager
            .detach_recorder(&self.project.audio.channels);
    }

    fn unique_output_path(&self, prefix: &str) -> PathBuf {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let ext = self.project.recording.container.extension();
        self.project
            .recording
            .output_dir
            .join(format!("{prefix}_{now_secs}.{ext}"))
    }

    fn start_recording(&mut self) {
        if let Err(err) = self.ensure_output_session(false) {
            self.set_status(err, true);
            return;
        }
        let output_path = self.unique_output_path("vexs");
        let audio_bitrate = self.project.recording.audio_bitrate_kbps;
        let extra = if self.project.recording.multitrack_audio {
            self.audio_manager
                .attach_recorder(&self.project.audio.channels, true)
                .map_or_else(|_| Vec::new(), |(_, e)| e)
        } else {
            Vec::new()
        };

        let Some(session) = self.output_session.as_ref() else {
            return;
        };
        match session.start_recording(output_path.clone(), audio_bitrate, extra) {
            Ok(()) => {
                let enc = session.active_encoder().display_label();
                self.set_status(
                    format!("Enregistrement démarré ({enc}) → {}", output_path.display()),
                    false,
                );
            }
            Err(err) => {
                self.set_status(format!("Échec démarrage enregistrement : {err}"), true);
                self.teardown_session_if_idle();
            }
        }
    }

    fn stop_recording(&mut self) {
        let Some(session) = self.output_session.as_ref() else {
            return;
        };
        let res = session.stop_recording();
        self.teardown_session_if_idle();
        match res {
            Ok(path) => {
                self.last_saved_clip = Some(path.clone());
                self.set_status(
                    format!("Enregistrement sauvegardé : {}", path.display()),
                    false,
                );
            }
            Err(err) => self.set_status(format!("Erreur arrêt enregistrement : {err}"), true),
        }
    }

    fn start_streaming(&mut self) {
        if let Err(err) = self.ensure_output_session(true) {
            self.set_status(err, true);
            return;
        }
        let Some(session) = self.output_session.as_ref() else {
            return;
        };
        match session.start_streaming(
            self.project.streaming.protocol,
            self.project.streaming.server_url.clone(),
            self.project.streaming.stream_key.clone(),
        ) {
            Ok(()) => {
                let enc = session.active_encoder().display_label();
                self.set_status(
                    format!(
                        "Stream en direct démarré ({enc} • {})",
                        self.project.streaming.protocol.display_name()
                    ),
                    false,
                );
            }
            Err(err) => {
                self.set_status(format!("Échec connexion stream : {err}"), true);
                self.teardown_session_if_idle();
            }
        }
    }

    fn stop_streaming(&mut self) {
        let Some(session) = self.output_session.as_ref() else {
            return;
        };
        let res = session.stop_streaming();
        self.teardown_session_if_idle();
        match res {
            Ok(()) => self.set_status("Stream arrêté", false),
            Err(err) => self.set_status(format!("Erreur arrêt stream : {err}"), true),
        }
    }

    fn toggle_replay_buffer(&mut self) {
        let currently_active = self
            .output_session
            .as_ref()
            .is_some_and(|s| s.telemetry().replay_active);
        if currently_active {
            if let Some(session) = self.output_session.as_ref() {
                let _ = session.set_replay_buffer(false, self.project.replay.duration_secs);
            }
            self.teardown_session_if_idle();
            self.set_status("Replay Buffer arrêté", false);
        } else {
            if let Err(err) = self.ensure_output_session(false) {
                self.set_status(err, true);
                return;
            }
            if let Some(session) = self.output_session.as_ref() {
                match session.set_replay_buffer(true, self.project.replay.duration_secs) {
                    Ok(()) => {
                        self.last_replay_duration_secs = self.project.replay.duration_secs;
                        self.set_status(
                            format!(
                                "Replay Buffer actif ({} s, raccourci {})",
                                self.project.replay.duration_secs, self.project.replay.save_hotkey
                            ),
                            false,
                        );
                    }
                    Err(err) => {
                        self.set_status(format!("Erreur Replay Buffer : {err}"), true);
                        self.teardown_session_if_idle();
                    }
                }
            }
        }
    }

    fn save_replay_now(&mut self) {
        let Some(session) = self.output_session.as_ref() else {
            self.set_status("Démarrez d'abord le Replay Buffer", true);
            return;
        };
        if !session.telemetry().replay_active {
            self.set_status("Le Replay Buffer n'est pas actif", true);
            return;
        }
        let path = self.unique_output_path("replay");
        match session.save_replay(path) {
            Ok(saved) => {
                self.last_saved_clip = Some(saved.clone());
                self.set_status(format!("Replay sauvegardé → {}", saved.display()), false);
            }
            Err(err) => self.set_status(format!("Replay indisponible : {err}"), true),
        }
    }

    fn refresh_webcams(&mut self) {
        match list_webcams() {
            Ok(devices) => {
                self.webcam_picker.devices = devices;
                self.webcam_picker.error = None;
                if self.webcam_picker.selected_index >= self.webcam_picker.devices.len() {
                    self.webcam_picker.selected_index = 0;
                }
            }
            Err(err) => {
                self.webcam_picker.devices.clear();
                self.webcam_picker.error = Some(err.to_string());
            }
        }
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_message = Some((msg.into(), is_error));
    }

    fn after_project_restore(&mut self) {
        self.hotkeys
            .set_replay_shortcut(&self.project.replay.save_hotkey);
        self.settings_modal.hotkey_draft = self.project.replay.save_hotkey.clone();
        self.last_replay_duration_secs = self.project.replay.duration_secs;
        let prog_valid = self
            .program_scene_id
            .is_some_and(|pid| self.project.scenes.iter().any(|s| s.id == pid));
        if !prog_valid {
            self.program_scene_id = self.project.active_scene_id;
        }
        let sel_valid = self.selected_item_id.is_some_and(|sid| {
            self.project
                .active_scene()
                .is_some_and(|s| s.find_item(sid).is_some())
        });
        if !sel_valid {
            self.selected_item_id = None;
        }
        self.drag_state = None;
        self.drag_snapshot = None;
        self.inspector_snapshot = None;
        if self.project.ui_mode == UiMode::Simple {
            self.studio_mode = false;
        }
        self.push_render_snapshot_if_changed();
    }

    fn push_render_snapshot_if_changed(&mut self) {
        let program_id = self
            .program_scene_id
            .filter(|id| self.project.scenes.iter().any(|s| s.id == *id))
            .or(self.project.active_scene_id);
        let preview_id = if self.studio_mode && self.project.ui_mode == UiMode::Advanced {
            self.project.active_scene_id
        } else {
            None
        };
        let has_audio_channels = !self.project.audio.channels.is_empty();
        let next_cache = RenderSnapshotCache {
            canvas: self.project.canvas,
            scenes: self.project.scenes.clone(),
            program_scene_id: program_id,
            preview_scene_id: preview_id,
            multiview_open: self.multiview_open,
            has_audio_channels,
        };
        if self.last_pushed_snapshot.as_ref() == Some(&next_cache) {
            return;
        }
        self.render_worker.update_snapshot(RenderSceneSnapshot {
            canvas: next_cache.canvas,
            scenes: next_cache.scenes.clone(),
            program_scene_id: next_cache.program_scene_id,
            preview_scene_id: next_cache.preview_scene_id,
            multiview_open: next_cache.multiview_open,
            has_audio_channels: next_cache.has_audio_channels,
        });
        self.last_pushed_snapshot = Some(next_cache);
    }

    fn add_image_path(&mut self, path: PathBuf) {
        let before = self.project.clone();
        let mut item = build_image_item(path, &self.project);
        let id = item.id;
        item.transform.position = [120.0, 120.0];
        if let Some(scene) = self.project.active_scene_mut() {
            scene.add_item(item);
            self.selected_item_id = Some(id);
            self.pending_fit_ids.push(id);
            self.history.record("Ajouter image", before);
            self.set_status("Image ajoutée à la scène", false);
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });

        for path in dropped {
            let is_supported = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "webp"
                    )
                });
            if is_supported {
                self.add_image_path(path);
            } else {
                self.set_status("Format ignoré (utilisez PNG, JPEG ou WebP)", true);
            }
        }
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }

        if ctx.input(|i| i.modifiers.ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z)) {
            self.apply_action(UiAction::Undo);
            return;
        }
        if ctx.input(|i| {
            i.modifiers.ctrl
                && (i.key_pressed(egui::Key::Y)
                    || (i.modifiers.shift && i.key_pressed(egui::Key::Z)))
        }) {
            self.apply_action(UiAction::Redo);
            return;
        }
        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::M)) {
            self.apply_action(UiAction::AddChapterMarker);
            return;
        }

        let triggered_macro_id = self.project.macros.iter().find_map(|m| {
            if !m.enabled {
                return None;
            }
            if let MacroTrigger::ManualHotkey { shortcut } = &m.trigger
                && shortcut_pressed(ctx, shortcut)
            {
                return Some(m.id);
            }
            None
        });
        if let Some(id) = triggered_macro_id {
            self.trigger_macro_by_id(id);
            return;
        }

        let Some(sel_id) = self.selected_item_id else {
            return;
        };

        if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::F)) {
            self.apply_action(UiAction::FitSourceToCanvas(sel_id));
            return;
        }

        let delete_pressed = ctx.input(|i| i.key_pressed(egui::Key::Delete));
        if delete_pressed {
            self.apply_action(UiAction::RemoveSource(sel_id));
            return;
        }

        let step = if ctx.input(|i| i.modifiers.shift) {
            10.0
        } else {
            1.0
        };
        let (dx, dy) = ctx.input(|i| {
            let mut x = 0.0;
            let mut y = 0.0;
            if i.key_pressed(egui::Key::ArrowLeft) {
                x -= step;
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                x += step;
            }
            if i.key_pressed(egui::Key::ArrowUp) {
                y -= step;
            }
            if i.key_pressed(egui::Key::ArrowDown) {
                y += step;
            }
            (x, y)
        });

        if dx != 0.0 || dy != 0.0 {
            let before = self.project.clone();
            if let Some(scene) = self.project.active_scene_mut() {
                let locked = scene
                    .find_item(sel_id)
                    .is_none_or(|item| scene.is_effectively_locked(item));
                if !locked && let Some(item) = scene.find_item_mut(sel_id) {
                    item.transform.position[0] += dx;
                    item.transform.position[1] += dy;
                    self.history.record("Déplacer source", before);
                }
            }
        }
    }

    fn apply_action(&mut self, action: UiAction) {
        match action {
            UiAction::None => {}
            UiAction::AddImageFromDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                    .pick_file()
                {
                    self.add_image_path(path);
                }
            }
            UiAction::AddScreenCapture => {
                let before = self.project.clone();
                let item = SceneItem::new(
                    "Capture Écran / Fenêtre",
                    SourceKind::ScreenCapture {
                        restore_token: None,
                        show_cursor: true,
                        target: ScreenCaptureTarget::MonitorAndWindow,
                    },
                );
                let id = item.id;
                if let Some(scene) = self.project.active_scene_mut() {
                    scene.add_item(item);
                    self.selected_item_id = Some(id);
                    self.history.record("Ajouter capture écran", before);
                    self.set_status(
                        "Sélectionnez l'écran ou la fenêtre dans le portail système...",
                        false,
                    );
                }
            }
            UiAction::OpenWebcamPicker => {
                self.refresh_webcams();
                self.webcam_picker.open = true;
            }
            UiAction::RefreshWebcams => {
                self.refresh_webcams();
            }
            UiAction::AddWebcam {
                device,
                width,
                height,
                fps,
            } => {
                let before = self.project.clone();
                let item = SceneItem::new(
                    format!("Webcam ({})", device.name),
                    SourceKind::Webcam {
                        device_index: device.index,
                        device_name: device.name,
                        preferred_width: width,
                        preferred_height: height,
                        preferred_fps: fps,
                    },
                );
                let id = item.id;
                if let Some(scene) = self.project.active_scene_mut() {
                    scene.add_item(item);
                    self.selected_item_id = Some(id);
                    self.history.record("Ajouter webcam", before);
                    self.set_status("Webcam ajoutée à la scène", false);
                }
            }
            UiAction::RepickScreenCapture(id) => {
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                    && let SourceKind::ScreenCapture { restore_token, .. } = &mut item.kind
                {
                    *restore_token = None;
                }
                self.push_render_snapshot_if_changed();
                self.render_worker.restart_capture(id);
                self.set_status(
                    "Sélectionnez la nouvelle source dans le portail système...",
                    false,
                );
            }
            UiAction::AddColorSource => {
                let before = self.project.clone();
                let mut item = SceneItem::new(
                    "Couleur unie",
                    SourceKind::Color {
                        rgba: [0.18, 0.45, 0.85, 1.0],
                    },
                );
                item.transform.position = [160.0, 140.0];
                let id = item.id;
                if let Some(scene) = self.project.active_scene_mut() {
                    scene.add_item(item);
                    self.selected_item_id = Some(id);
                    self.history.record("Ajouter couleur", before);
                }
            }
            UiAction::AddFrameSource => {
                let before = self.project.clone();
                let mut item = SceneItem::new(
                    "Cadre Webcam",
                    SourceKind::Frame {
                        rgba: [0.22, 0.74, 0.97, 1.0],
                        size: [480, 270],
                        border_thickness: 6.0,
                        corner_radius: 10.0,
                    },
                );
                item.transform.center_in_canvas(
                    [480.0, 270.0],
                    [
                        self.project.canvas.width as f32,
                        self.project.canvas.height as f32,
                    ],
                );
                let id = item.id;
                if let Some(scene) = self.project.active_scene_mut() {
                    scene.add_item(item);
                    self.selected_item_id = Some(id);
                    self.history.record("Ajouter cadre", before);
                    self.set_status("Cadre ajouté à la scène", false);
                }
            }
            UiAction::AddTextSource => {
                let before = self.project.clone();
                let mut item = SceneItem::new(
                    "Texte",
                    SourceKind::Text {
                        text: "VEXS".to_owned(),
                        font_size: 56.0,
                        color: [1.0, 1.0, 1.0, 1.0],
                        drop_shadow: true,
                        shadow_color: [0.0, 0.0, 0.0, 0.8],
                        monospace: false,
                        read_from_file: false,
                        file_path: None,
                    },
                );
                item.transform.position = [
                    (self.project.canvas.width as f32) * 0.06,
                    (self.project.canvas.height as f32) * 0.06,
                ];
                let id = item.id;
                if let Some(scene) = self.project.active_scene_mut() {
                    scene.add_item(item);
                    self.selected_item_id = Some(id);
                    self.history.record("Ajouter texte", before);
                    self.set_status("Source Texte ajoutée", false);
                }
            }
            UiAction::PickTextFile(id) => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Fichiers texte", &["txt", "log"])
                    .pick_file()
                {
                    let before = self.project.clone();
                    if let Some(scene) = self.project.active_scene_mut()
                        && let Some(item) = scene.find_item_mut(id)
                        && let SourceKind::Text {
                            read_from_file,
                            file_path,
                            ..
                        } = &mut item.kind
                    {
                        *read_from_file = true;
                        *file_path = Some(path);
                        self.history.record("Lier fichier texte", before);
                        self.set_status("Fichier .txt associé à la source Texte", false);
                    }
                }
            }
            UiAction::AddNestedScene(child_id) => {
                if let Some(active_id) = self.project.active_scene_id {
                    if self.project.would_create_scene_cycle(active_id, child_id) {
                        self.set_status("Impossible : boucle de scènes imbriquées détectée", true);
                    } else {
                        let before = self.project.clone();
                        let child_name = self
                            .project
                            .scenes
                            .iter()
                            .find(|s| s.id == child_id)
                            .map_or_else(|| "Scène imbriquée".to_owned(), |s| s.name.clone());
                        let mut item = SceneItem::new(
                            format!("Scène ({child_name})"),
                            SourceKind::NestedScene { scene_id: child_id },
                        );
                        item.transform.scale = [0.45, 0.45];
                        item.transform.position = [40.0, 40.0];
                        let id = item.id;
                        if let Some(scene) = self.project.active_scene_mut() {
                            scene.add_item(item);
                            self.selected_item_id = Some(id);
                            self.history.record("Ajouter scène imbriquée", before);
                            self.set_status("Scène imbriquée ajoutée", false);
                        }
                    }
                }
            }
            UiAction::AddMediaFileFromDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Vidéos / Médias", &["mp4", "mkv", "webm", "mov", "avi"])
                    .pick_file()
                {
                    let before = self.project.clone();
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("Média")
                        .to_owned();
                    let item = SceneItem::new(
                        name.clone(),
                        SourceKind::MediaFile {
                            path,
                            looping: true,
                            playing: true,
                        },
                    );
                    let source_id = item.id;
                    if let Some(scene) = self.project.active_scene_mut() {
                        scene.add_item(item);
                        self.selected_item_id = Some(source_id);
                        self.pending_fit_ids.push(source_id);
                        self.project
                            .audio
                            .channels
                            .push(AudioChannelConfig::with_source(
                                format!("Média : {name}"),
                                AudioSourceKind::MediaSource { source_id },
                            ));
                        self.history.record("Ajouter média", before);
                        self.set_status(format!("Média ajouté : {name}"), false);
                    }
                }
            }
            UiAction::RestartMedia(id) => {
                self.render_worker.restart_media(id);
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                    && let SourceKind::MediaFile { playing, .. } = &mut item.kind
                {
                    *playing = true;
                }
            }
            UiAction::SaveProjectDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Projet VEXS (TOML)", &["toml"])
                    .set_file_name("vexs_project.toml")
                    .save_file()
                {
                    match self.project.save_to_file(&path) {
                        Ok(()) => self.set_status("Projet enregistré", false),
                        Err(err) => self.set_status(format!("Échec sauvegarde : {err}"), true),
                    }
                }
            }
            UiAction::LoadProjectDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Projet VEXS (TOML)", &["toml"])
                    .pick_file()
                {
                    match StudioProject::load_from_file(&path) {
                        Ok(loaded) => {
                            self.project = loaded;
                            self.history.clear();
                            self.program_scene_id = self.project.active_scene_id;
                            self.after_project_restore();
                            self.set_status("Projet chargé", false);
                        }
                        Err(err) => self.set_status(format!("Échec chargement : {err}"), true),
                    }
                }
            }
            UiAction::SwitchScene(id) => {
                let prev_id = self.project.active_scene().map(|s| s.id);
                let changed = prev_id != Some(id);
                if let Err(err) = self.project.set_active_scene(id) {
                    self.set_status(format!("Erreur scène : {err}"), true);
                } else {
                    if !self.studio_mode {
                        self.program_scene_id = Some(id);
                        if changed {
                            self.push_render_snapshot_if_changed();
                            self.render_worker
                                .trigger_transition(self.project.transition.clone());
                            self.trigger_macros_for_scene_change(prev_id, id);
                        }
                    } else if changed {
                        self.trigger_macros_for_scene_change(prev_id, id);
                    }
                    self.selected_item_id = None;
                    self.drag_state = None;
                    self.drag_snapshot = None;
                }
            }
            UiAction::AddScene(name) => {
                let before = self.project.clone();
                let id = self.project.add_scene(name);
                let _ = self.project.set_active_scene(id);
                if !self.studio_mode {
                    self.program_scene_id = Some(id);
                }
                self.selected_item_id = None;
                self.history.record("Ajouter scène", before);
            }
            UiAction::RemoveScene(id) => {
                let before = self.project.clone();
                match self.project.remove_scene(id) {
                    Ok(_) => {
                        if self.program_scene_id == Some(id) {
                            self.program_scene_id = self.project.active_scene_id;
                        }
                        self.selected_item_id = None;
                        self.drag_state = None;
                        self.history.record("Supprimer scène", before);
                    }
                    Err(err) => self.set_status(format!("{err}"), true),
                }
            }
            UiAction::RemoveSource(id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut() {
                    if let Err(err) = scene.remove_item(id) {
                        self.set_status(format!("{err}"), true);
                    } else {
                        self.project.audio.channels.retain(|ch| {
                            !matches!(
                                ch.source_kind,
                                AudioSourceKind::MediaSource { source_id } if source_id == id
                            )
                        });
                        if self.selected_item_id == Some(id) {
                            self.selected_item_id = None;
                        }
                        self.history.record("Supprimer source", before);
                    }
                }
            }
            UiAction::MoveSourceForward(id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut()
                    && scene.move_item_forward(id).is_ok()
                {
                    self.history.record("Monter source", before);
                }
            }
            UiAction::MoveSourceBackward(id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut()
                    && scene.move_item_backward(id).is_ok()
                {
                    self.history.record("Descendre source", before);
                }
            }
            UiAction::FitSourceToCanvas(id) => {
                let before = self.project.clone();
                let canvas_size = [
                    self.project.canvas.width as f32,
                    self.project.canvas.height as f32,
                ];
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                {
                    let nat = self.size_lookup.item_natural_size(item);
                    item.transform.fit_to_canvas(nat, canvas_size);
                    self.history.record("Ajuster source au canevas", before);
                }
            }
            UiAction::CenterSourceInCanvas(id) => {
                let before = self.project.clone();
                let canvas_size = [
                    self.project.canvas.width as f32,
                    self.project.canvas.height as f32,
                ];
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                {
                    let nat = self.size_lookup.item_natural_size(item);
                    item.transform.center_in_canvas(nat, canvas_size);
                    self.history.record("Centrer source", before);
                }
            }
            UiAction::ResetSourceTransform(id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                {
                    item.transform = vexs_core::Transform2D::default();
                    self.history.record("Réinitialiser transformation", before);
                }
            }
            UiAction::OpenAudioPicker => {
                self.refresh_audio_sources();
                self.audio_picker.open = true;
            }
            UiAction::RefreshAudioSources => {
                self.refresh_audio_sources();
            }
            UiAction::AddAudioSource { name, kind } => {
                let before = self.project.clone();
                let channel = AudioChannelConfig::with_source(name.clone(), kind);
                self.project.audio.channels.push(channel);
                self.history.record("Ajouter piste audio", before);
                self.set_status(format!("Piste audio ajoutée : {name}"), false);
            }
            UiAction::RemoveAudioTrack(id) => {
                let before = self.project.clone();
                self.project.audio.channels.retain(|ch| ch.id != id);
                self.history.record("Supprimer piste audio", before);
            }
            UiAction::RetryFailedAudioTracks => {
                self.audio_manager.retry_failed_tracks();
                self.set_status("Reconnexion des pistes audio...", false);
            }
            UiAction::ToggleRecording => {
                let is_rec = self
                    .output_session
                    .as_ref()
                    .is_some_and(|s| s.telemetry().record_active);
                if is_rec {
                    self.stop_recording();
                } else {
                    self.start_recording();
                }
            }
            UiAction::ToggleStream => {
                let is_live = self
                    .output_session
                    .as_ref()
                    .is_some_and(|s| s.telemetry().stream_active);
                if is_live {
                    self.stop_streaming();
                } else {
                    self.start_streaming();
                }
            }
            UiAction::ToggleReplayBuffer => {
                self.toggle_replay_buffer();
            }
            UiAction::SaveReplay => {
                self.save_replay_now();
            }
            UiAction::ToggleStudioMode => {
                self.studio_mode = !self.studio_mode;
                if self.program_scene_id.is_none() {
                    self.program_scene_id = self.project.active_scene_id;
                }
                if !self.studio_mode
                    && let Some(prog_id) = self.program_scene_id
                {
                    let _ = self.project.set_active_scene(prog_id);
                }
            }
            UiAction::TriggerStudioTransition => {
                if let Some(preview_id) = self.project.active_scene_id {
                    let prev_prog = self.program_scene_id;
                    self.program_scene_id = Some(preview_id);
                    self.push_render_snapshot_if_changed();
                    self.render_worker
                        .trigger_transition(self.project.transition.clone());
                    if prev_prog != Some(preview_id) {
                        self.trigger_macros_for_scene_change(prev_prog, preview_id);
                    }
                }
            }
            UiAction::ToggleUiMode => {
                self.project.ui_mode = match self.project.ui_mode {
                    UiMode::Simple => UiMode::Advanced,
                    UiMode::Advanced => UiMode::Simple,
                };
                if self.project.ui_mode == UiMode::Simple {
                    self.studio_mode = false;
                    if let Some(active_id) = self.project.active_scene_id {
                        self.program_scene_id = Some(active_id);
                    }
                    self.set_status("Mode Simple activé", false);
                } else {
                    self.set_status("Mode Avancé activé", false);
                }
            }
            UiAction::ToggleMultiview => {
                self.multiview_open = !self.multiview_open;
            }
            UiAction::Undo => {
                if let Some(label) = self.history.undo(&mut self.project) {
                    self.after_project_restore();
                    self.set_status(format!("Annulé : {label}"), false);
                }
            }
            UiAction::Redo => {
                if let Some(label) = self.history.redo(&mut self.project) {
                    self.after_project_restore();
                    self.set_status(format!("Rétabli : {label}"), false);
                }
            }
            UiAction::CreateGroupFromSelected => {
                let before = self.project.clone();
                let sel = self.selected_item_id;
                let folder_num = self.project.active_scene().map_or(1, |s| {
                    s.items
                        .iter()
                        .filter(|it| matches!(it.kind, SourceKind::Group { .. }))
                        .count()
                        + 1
                });
                if let Some(scene) = self.project.active_scene_mut() {
                    let children: Vec<SourceId> = sel
                        .into_iter()
                        .filter(|id| {
                            scene
                                .find_item(*id)
                                .is_some_and(|it| !matches!(it.kind, SourceKind::Group { .. }))
                        })
                        .collect();
                    let gid = scene.create_group(format!("Dossier {folder_num}"), &children);
                    self.selected_item_id = Some(gid);
                    self.history.record("Créer un dossier", before);
                    self.set_status("Dossier de sources créé", false);
                }
            }
            UiAction::AssignToGroup(item_id, maybe_group_id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(item_id)
                    && !matches!(item.kind, SourceKind::Group { .. })
                {
                    item.group_id = maybe_group_id;
                    self.history.record("Déplacer dans un dossier", before);
                }
            }
            UiAction::UngroupFolder(folder_id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut() {
                    match scene.ungroup(folder_id) {
                        Ok(_) => {
                            if self.selected_item_id == Some(folder_id) {
                                self.selected_item_id = None;
                            }
                            self.history.record("Dissocier le dossier", before);
                            self.set_status("Dossier dissocié", false);
                        }
                        Err(err) => self.set_status(format!("{err}"), true),
                    }
                }
            }
            UiAction::AddChapterMarker => {
                if let Some(session) = self.output_session.as_ref() {
                    let next_idx = session.telemetry().chapter_count + 1;
                    match session.add_chapter_marker(format!("Chapitre {next_idx}")) {
                        Ok(ch) => {
                            let secs = ch.start_ms / 1000;
                            self.set_status(
                                format!(
                                    "🚩 {} ajouté ({:02}:{:02})",
                                    ch.title,
                                    secs / 60,
                                    secs % 60
                                ),
                                false,
                            );
                        }
                        Err(err) => self.set_status(format!("Chapitre impossible : {err}"), true),
                    }
                } else {
                    self.set_status("Démarrez un enregistrement pour poser un chapitre", true);
                }
            }
            UiAction::OpenTrimLastClip => {
                if let Some(path) = self.last_saved_clip.clone() {
                    match probe_media_duration_secs(&path) {
                        Ok(dur) => {
                            self.trim_modal = TrimModalState {
                                open: true,
                                source_path: Some(path),
                                duration_secs: dur,
                                start_secs: 0.0,
                                end_secs: dur,
                                status: None,
                            };
                        }
                        Err(err) => {
                            self.set_status(format!("Impossible de lire le clip : {err}"), true);
                        }
                    }
                } else {
                    self.set_status("Aucun enregistrement ou replay récent à découper", true);
                }
            }
            UiAction::ExecuteTrim {
                src,
                start_secs,
                end_secs,
            } => {
                let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("clip");
                let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("mkv");
                let stamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                let dst = src.with_file_name(format!("{stem}_trim_{stamp}.{ext}"));
                match trim_media_lossless(&src, &dst, start_secs, end_secs) {
                    Ok(saved) => {
                        let msg = format!("Clip découpé sans ré-encodage → {}", saved.display());
                        self.trim_modal.status = Some((msg.clone(), false));
                        self.set_status(msg, false);
                    }
                    Err(err) => {
                        let msg = format!("Échec découpe : {err}");
                        self.trim_modal.status = Some((msg.clone(), true));
                        self.set_status(msg, true);
                    }
                }
            }
            UiAction::OpenSettings => {
                self.settings_modal.hotkey_draft = self.project.replay.save_hotkey.clone();
                self.settings_modal.open = true;
            }
            UiAction::OpenAbout => {
                self.about_open = true;
            }
            UiAction::OpenMacros => {
                self.macros_modal.open = true;
                if self.macros_modal.selected_id.is_none() {
                    self.macros_modal.selected_id = self.project.macros.first().map(|m| m.id);
                }
            }
            UiAction::RunMacro(id) => {
                self.trigger_macro_by_id(id);
            }
            UiAction::PickLumaMatteMask => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(
                        "Masque Luma (PNG/JPG/WebP)",
                        &["png", "jpg", "jpeg", "webp"],
                    )
                    .pick_file()
                {
                    let before = self.project.clone();
                    let softness = match self.project.transition.kind {
                        TransitionKind::LumaMatte { softness, .. } => softness,
                        _ => 0.08,
                    };
                    self.project.transition.kind = TransitionKind::LumaMatte {
                        mask_path: Some(path),
                        softness,
                    };
                    self.history.record("Choisir masque LumaMatte", before);
                }
            }
            UiAction::ClearLumaMatteMask => {
                if matches!(
                    self.project.transition.kind,
                    TransitionKind::LumaMatte { .. }
                ) {
                    let before = self.project.clone();
                    if let TransitionKind::LumaMatte {
                        ref mut mask_path, ..
                    } = self.project.transition.kind
                    {
                        *mask_path = None;
                    }
                    self.history
                        .record("Réinitialiser masque LumaMatte", before);
                }
            }
            UiAction::PickTransitionShader => {
                let start_dir = TransitionConfig::custom_transitions_dir()
                    .inspect(|d| {
                        let _ = std::fs::create_dir_all(d);
                    })
                    .unwrap_or_else(|| PathBuf::from("."));
                if let Some(path) = rfd::FileDialog::new()
                    .set_directory(start_dir)
                    .add_filter("Shader WGSL", &["wgsl"])
                    .pick_file()
                {
                    let before = self.project.clone();
                    self.project.transition.kind = TransitionKind::CustomShader {
                        shader_path: Some(path.clone()),
                    };
                    self.discovered_shaders =
                        TransitionConfig::discover_custom_transition_shaders();
                    self.history
                        .record("Importer shader transition .wgsl", before);
                    self.set_status(format!("Shader chargé : {}", path.display()), false);
                }
            }
            UiAction::OpenTransitionsFolder => {
                if let Some(dir) = TransitionConfig::custom_transitions_dir() {
                    let _ = std::fs::create_dir_all(&dir);
                    self.discovered_shaders =
                        TransitionConfig::discover_custom_transition_shaders();
                    self.set_status(format!("Dossier transitions : {}", dir.display()), false);
                }
            }
            UiAction::RefreshTransitionShaders => {
                self.discovered_shaders = TransitionConfig::discover_custom_transition_shaders();
                self.set_status(
                    format!(
                        "{} shader(s) .wgsl détecté(s)",
                        self.discovered_shaders.len()
                    ),
                    false,
                );
            }
            UiAction::PickCustomFilterShader {
                item_id,
                filter_idx,
            } => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Shader WGSL", &["wgsl"])
                    .pick_file()
                {
                    let before = self.project.clone();
                    if let Some(scene) = self.project.active_scene_mut() {
                        let target_filters = if let Some(sid) = item_id {
                            scene.find_item_mut(sid).map(|i| &mut i.filters)
                        } else {
                            Some(&mut scene.filters)
                        };
                        if let Some(filters) = target_filters
                            && let Some(VideoFilter::CustomShader { shader_path, .. }) =
                                filters.get_mut(filter_idx)
                        {
                            *shader_path = Some(path.clone());
                            self.history.record("Charger filtre .wgsl", before);
                            self.set_status(format!("Filtre .wgsl : {}", path.display()), false);
                        }
                    }
                }
            }
            UiAction::TestTransition => {
                self.push_render_snapshot_if_changed();
                self.render_worker
                    .trigger_transition(self.project.transition.clone());
            }
            UiAction::ApplyReplayHotkey(shortcut) => {
                let before = self.project.clone();
                self.project.replay.save_hotkey = shortcut.clone();
                self.hotkeys.set_replay_shortcut(&shortcut);
                self.history.record("Modifier raccourci Replay", before);
                self.set_status(format!("Raccourci Replay mis à jour : {shortcut}"), false);
            }
            UiAction::ApplyEncodingPreset(preset) => {
                let before = self.project.clone();
                self.project.apply_encoding_preset(preset);
                self.last_replay_duration_secs = self.project.replay.duration_secs;
                self.history.record("Appliquer preset", before);
                self.set_status(
                    format!("Preset appliqué : {}", preset.display_name()),
                    false,
                );
            }
            UiAction::ChooseRecordingDir => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_directory(&self.project.recording.output_dir)
                    .pick_folder()
                {
                    let before = self.project.clone();
                    self.project.recording.output_dir = dir;
                    self.history
                        .record("Changer dossier enregistrement", before);
                }
            }
        }
    }

    fn sync_render_thread(&mut self, frame: &eframe::Frame) {
        let Some(render_state) = frame.wgpu_render_state() else {
            return;
        };

        if let Some(fb) = self.render_worker.poll_feedback() {
            self.size_lookup = fb.size_lookup;
            self.capture_snapshot = fb.capture_snapshot;
            self.shader_errors = fb.shader_errors;

            for (source_id, new_token) in fb.updated_restore_tokens {
                for scene in &mut self.project.scenes {
                    if let Some(item) = scene.find_item_mut(source_id)
                        && let SourceKind::ScreenCapture {
                            restore_token: token_slot,
                            ..
                        } = &mut item.kind
                    {
                        *token_slot = Some(new_token.clone());
                    }
                }
            }

            self.pending_fit_ids.extend(fb.newly_ready_sources);

            if let Some(err_msg) = fb.error_message
                && self.status_message.is_none()
            {
                self.set_status(err_msg, true);
            }

            if let Some(frame) = fb.program_preview_frame {
                upload_frame_to_ui_texture(
                    render_state,
                    "ui_program_preview",
                    &mut self.canvas_gpu_texture,
                    &mut self.canvas_texture_size,
                    self.canvas_texture_id,
                    &frame,
                );
                self.render_worker.recycle_program_buffer(frame.data);
            }

            if let Some(frame) = fb.studio_preview_frame {
                upload_frame_to_ui_texture(
                    render_state,
                    "ui_studio_preview",
                    &mut self.preview_gpu_texture,
                    &mut self.preview_texture_size,
                    self.preview_texture_id,
                    &frame,
                );
                self.render_worker.recycle_studio_buffer(frame.data);
            }

            if self.multiview_open {
                let active_scene_ids: std::collections::HashSet<SceneId> =
                    self.project.scenes.iter().map(|s| s.id).collect();
                {
                    let mut renderer = render_state.renderer.write();
                    self.multiview_textures.retain(|id, tex_id| {
                        if active_scene_ids.contains(id) {
                            true
                        } else {
                            renderer.free_texture(tex_id);
                            false
                        }
                    });
                }
                self.multiview_gpu_textures
                    .retain(|id, _| active_scene_ids.contains(id));

                for (scene_id, frame) in fb.multiview_frames {
                    if frame.width < 2 || frame.height < 2 {
                        self.render_worker
                            .recycle_multiview_buffer(scene_id, frame.data);
                        continue;
                    }
                    let tex_id = match self.multiview_textures.get(&scene_id).copied() {
                        Some(id) => id,
                        None => {
                            let (tex, view) = create_ui_preview_texture(
                                &render_state.device,
                                "ui_multiview_preview",
                                frame.width,
                                frame.height,
                            );
                            let id = render_state.renderer.write().register_native_texture(
                                &render_state.device,
                                &view,
                                wgpu::FilterMode::Linear,
                            );
                            self.multiview_textures.insert(scene_id, id);
                            self.multiview_gpu_textures
                                .insert(scene_id, (tex, [frame.width, frame.height]));
                            id
                        }
                    };
                    if let Some((tex, size)) = self.multiview_gpu_textures.get_mut(&scene_id) {
                        upload_frame_to_ui_texture(
                            render_state,
                            "ui_multiview_preview",
                            tex,
                            size,
                            tex_id,
                            &frame,
                        );
                    }
                    self.render_worker
                        .recycle_multiview_buffer(scene_id, frame.data);
                }
            } else {
                for (scene_id, frame) in fb.multiview_frames {
                    self.render_worker
                        .recycle_multiview_buffer(scene_id, frame.data);
                }
            }
        }

        // Fit newly added oversized images/streams/media across active scene.
        let canvas_w = self.project.canvas.width as f32;
        let canvas_h = self.project.canvas.height as f32;
        if let Some(scene) = self.project.active_scene_mut() {
            for pending_id in self.pending_fit_ids.drain(..) {
                if let Some(item) = scene.find_item_mut(pending_id) {
                    let nat = self.size_lookup.item_natural_size(item);
                    if nat[0] > canvas_w * 0.85 || nat[1] > canvas_h * 0.85 {
                        item.transform
                            .fit_to_canvas(nat, [canvas_w * 0.75, canvas_h * 0.75]);
                        let rect = item.transform.canvas_rect(nat);
                        item.transform.position = [
                            (canvas_w - rect.width) * 0.5,
                            (canvas_h - rect.height) * 0.5,
                        ];
                    } else {
                        item.transform.position =
                            [(canvas_w - nat[0]) * 0.5, (canvas_h - nat[1]) * 0.5];
                    }
                }
            }
        }

        if let Some(audio_err) = self
            .audio_manager
            .sync_channels(&self.project.audio, &self.render_worker)
            && self.status_message.is_none()
        {
            self.set_status(audio_err, true);
        }

        // Update replay buffer window duration live if adjusted in Settings.
        if self.project.replay.duration_secs != self.last_replay_duration_secs {
            self.last_replay_duration_secs = self.project.replay.duration_secs;
            if let Some(session) = self.output_session.as_ref()
                && session.telemetry().replay_active
            {
                let _ = session.set_replay_buffer(true, self.project.replay.duration_secs);
            }
        }

        let mut record_err: Option<String> = None;
        let mut stream_err: Option<String> = None;
        if let Some(session) = self.output_session.as_ref() {
            let tel = session.telemetry();
            record_err = tel.record_error;
            stream_err = tel.stream_error;
        }
        if let Some(err) = record_err {
            self.stop_recording();
            self.set_status(format!("Enregistrement interrompu : {err}"), true);
        }
        if let Some(err) = stream_err {
            self.stop_streaming();
            self.set_status(format!("Stream interrompu : {err}"), true);
        }

        if self.last_autosave.elapsed() >= Duration::from_secs(30) {
            self.last_autosave = Instant::now();
            if let Err(err) = self.project.save_default_session() {
                warn!(error = %err, "periodic session auto-save failed");
            }
        }

        self.push_render_snapshot_if_changed();
    }

    fn trigger_macros_for_scene_change(&mut self, old_scene: Option<SceneId>, new_scene: SceneId) {
        if self.pending_macros.len() >= 16 {
            return;
        }
        let mut matched: Vec<Vec<MacroAction>> = Vec::new();
        for m in &self.project.macros {
            if !m.enabled || m.actions.is_empty() {
                continue;
            }
            match m.trigger {
                MacroTrigger::OnSceneLeave { scene_id } if old_scene == Some(scene_id) => {
                    matched.push(m.actions.clone());
                }
                MacroTrigger::OnSceneEnter { scene_id } if scene_id == new_scene => {
                    matched.push(m.actions.clone());
                }
                _ => {}
            }
        }
        let now = Instant::now();
        for actions in matched {
            self.pending_macros.push(PendingMacroRun {
                actions,
                next_idx: 0,
                resume_at: now,
            });
        }
    }

    fn trigger_macro_by_id(&mut self, id: MacroId) {
        if self.pending_macros.len() >= 16 {
            return;
        }
        if let Some(seq) = self.project.macros.iter().find(|m| m.id == id)
            && !seq.actions.is_empty()
        {
            self.pending_macros.push(PendingMacroRun {
                actions: seq.actions.clone(),
                next_idx: 0,
                resume_at: Instant::now(),
            });
            self.set_status(format!("Macro exécutée : {}", seq.name), false);
        }
    }

    fn step_pending_macros(&mut self, ctx: &egui::Context) {
        if self.pending_macros.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut runs = std::mem::take(&mut self.pending_macros);
        let mut earliest_wake: Option<Instant> = None;

        for run in &mut runs {
            while run.next_idx < run.actions.len() {
                if Instant::now() < run.resume_at {
                    earliest_wake =
                        Some(earliest_wake.map_or(run.resume_at, |cur| cur.min(run.resume_at)));
                    break;
                }
                let act = run.actions[run.next_idx].clone();
                run.next_idx += 1;
                match act {
                    MacroAction::SwitchScene { scene_id } => {
                        if self.project.set_active_scene(scene_id).is_ok() {
                            if !self.studio_mode {
                                self.program_scene_id = Some(scene_id);
                                self.push_render_snapshot_if_changed();
                                self.render_worker
                                    .trigger_transition(self.project.transition.clone());
                            }
                            self.selected_item_id = None;
                        }
                    }
                    MacroAction::SetSourceVisibility {
                        scene_id,
                        source_id,
                        visible,
                    } => {
                        if let Some(scene) =
                            self.project.scenes.iter_mut().find(|s| s.id == scene_id)
                            && let Some(item) = scene.find_item_mut(source_id)
                        {
                            item.visible = visible;
                        }
                    }
                    MacroAction::SetFilterParam {
                        scene_id,
                        source_id,
                        filter_index,
                        enabled,
                        intensity,
                    } => {
                        if let Some(scene) =
                            self.project.scenes.iter_mut().find(|s| s.id == scene_id)
                            && let Some(item) = scene.find_item_mut(source_id)
                            && let Some(filter) = item.filters.get_mut(filter_index)
                        {
                            match filter {
                                VideoFilter::ChromaKey {
                                    enabled: en,
                                    similarity,
                                    ..
                                } => {
                                    if let Some(v) = enabled {
                                        *en = v;
                                    }
                                    if let Some(val) = intensity {
                                        *similarity = val.clamp(0.01, 0.8);
                                    }
                                }
                                VideoFilter::ColorCorrection {
                                    enabled: en,
                                    brightness,
                                    ..
                                } => {
                                    if let Some(v) = enabled {
                                        *en = v;
                                    }
                                    if let Some(val) = intensity {
                                        *brightness = val.clamp(-0.5, 0.5);
                                    }
                                }
                                VideoFilter::RoundedMask {
                                    enabled: en,
                                    border_radius,
                                    ..
                                } => {
                                    if let Some(v) = enabled {
                                        *en = v;
                                    }
                                    if let Some(val) = intensity {
                                        *border_radius = val.max(0.0);
                                    }
                                }
                                VideoFilter::CustomShader {
                                    enabled: en,
                                    intensity: eff,
                                    ..
                                } => {
                                    if let Some(v) = enabled {
                                        *en = v;
                                    }
                                    if let Some(val) = intensity {
                                        *eff = val.clamp(0.0, 4.0);
                                    }
                                }
                            }
                        }
                    }
                    MacroAction::TriggerReplaySave => {
                        self.save_replay_now();
                    }
                    MacroAction::DelayMs { duration_ms } => {
                        let wake = Instant::now() + Duration::from_millis(duration_ms);
                        run.resume_at = wake;
                        earliest_wake = Some(earliest_wake.map_or(wake, |cur| cur.min(wake)));
                        break;
                    }
                }
            }
        }

        runs.retain(|r| r.next_idx < r.actions.len());
        self.pending_macros = runs;
        if let Some(wake) = earliest_wake {
            ctx.request_repaint_after(wake.saturating_duration_since(now));
        }
    }
}

fn shortcut_pressed(ctx: &egui::Context, raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut need_ctrl = false;
    let mut need_alt = false;
    let mut need_shift = false;
    let mut key_token: Option<&str> = None;
    for part in trimmed.split('+') {
        let tok = part.trim();
        if tok.eq_ignore_ascii_case("ctrl") || tok.eq_ignore_ascii_case("control") {
            need_ctrl = true;
        } else if tok.eq_ignore_ascii_case("alt") {
            need_alt = true;
        } else if tok.eq_ignore_ascii_case("shift") {
            need_shift = true;
        } else {
            key_token = Some(tok);
        }
    }
    let Some(key_name) = key_token.and_then(egui::Key::from_name) else {
        return false;
    };
    ctx.input(|i| {
        i.modifiers.ctrl == need_ctrl
            && i.modifiers.alt == need_alt
            && i.modifiers.shift == need_shift
            && i.key_pressed(key_name)
    })
}

impl eframe::App for VexsApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_dropped_files(&ctx);
        self.handle_keyboard_shortcuts(&ctx);
        self.step_pending_macros(&ctx);
        if self.hotkeys.poll_replay_triggered(&ctx) {
            self.save_replay_now();
        }

        let mut tray_actions = Vec::new();
        if let Some(tray) = self.tray.as_mut() {
            while let Some(act) = tray.poll_action() {
                tray_actions.push(act);
            }
        }
        for act in tray_actions {
            match act {
                TrayAction::ToggleVisibility => {
                    self.window_hidden = !self.window_hidden;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(!self.window_hidden));
                    if !self.window_hidden {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    }
                }
                TrayAction::SaveReplay => {
                    self.save_replay_now();
                }
                TrayAction::Quit => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }

        let mut ws_cmds = Vec::new();
        while let Some(cmd) = self.ws_server.poll_command() {
            ws_cmds.push(cmd);
        }
        for cmd in ws_cmds {
            let reply = match cmd.kind {
                WsCommandKind::SetCurrentScene(query) => {
                    let found = self
                        .project
                        .scenes
                        .iter()
                        .find(|s| {
                            s.id.to_string() == query || s.name.eq_ignore_ascii_case(query.trim())
                        })
                        .map(|s| (s.id, s.name.clone()));
                    match found {
                        Some((id, name)) => {
                            let prev_id = self.project.active_scene().map(|s| s.id);
                            let _ = self.project.set_active_scene(id);
                            self.program_scene_id = Some(id);
                            self.push_render_snapshot_if_changed();
                            self.render_worker
                                .trigger_transition(self.project.transition.clone());
                            if prev_id != Some(id) {
                                self.trigger_macros_for_scene_change(prev_id, id);
                            }
                            Ok(serde_json::json!({ "scene": name }))
                        }
                        None => Err(format!("Scène introuvable : {query}")),
                    }
                }
                WsCommandKind::SaveReplayBuffer => {
                    self.save_replay_now();
                    let ok = self
                        .output_session
                        .as_ref()
                        .is_some_and(|s| s.telemetry().replay_active);
                    if ok {
                        Ok(serde_json::json!({ "saved": true }))
                    } else {
                        Err("Replay Buffer inactif".to_owned())
                    }
                }
                WsCommandKind::ToggleRecord => {
                    self.apply_action(UiAction::ToggleRecording);
                    let active = self
                        .output_session
                        .as_ref()
                        .is_some_and(|s| s.telemetry().record_active);
                    Ok(serde_json::json!({ "recordingActive": active }))
                }
                WsCommandKind::ToggleStream => {
                    self.apply_action(UiAction::ToggleStream);
                    let active = self
                        .output_session
                        .as_ref()
                        .is_some_and(|s| s.telemetry().stream_active);
                    Ok(serde_json::json!({ "streamingActive": active }))
                }
            };
            let _ = cmd.reply_tx.send(reply);
        }

        self.sync_render_thread(frame);

        let telemetry: SessionTelemetry = self
            .output_session
            .as_ref()
            .map_or_else(SessionTelemetry::default, OutputSession::telemetry);
        let compositor_tel = self.render_worker.telemetry();

        let preview_name = self
            .project
            .active_scene()
            .map(|s| s.name.clone())
            .unwrap_or_default();
        let program_name = self
            .program_scene_id
            .and_then(|pid| self.project.scenes.iter().find(|s| s.id == pid))
            .map(|s| s.name.clone())
            .unwrap_or_else(|| preview_name.clone());
        self.ws_server.update_snapshot(StudioWsSnapshot {
            scenes: self
                .project
                .scenes
                .iter()
                .map(|s| WsSceneInfo {
                    id: s.id.to_string(),
                    name: s.name.clone(),
                })
                .collect(),
            current_preview_scene: preview_name.clone(),
            current_program_scene: program_name.clone(),
            studio_mode: self.studio_mode,
            recording_active: telemetry.record_active,
            streaming_active: telemetry.stream_active,
            replay_active: telemetry.replay_active,
        });

        let pointer_down = ctx.input(|i| i.pointer.any_down());

        let top_action = egui::Panel::top("top_bar").show(ui, |ui| {
            show_top_bar(
                ui,
                &self.project,
                &self.history,
                &telemetry,
                &self.logo_texture,
                self.studio_mode,
                self.multiview_open,
                &mut self.show_inspector,
                &self.status_message,
            )
        });
        self.apply_action(top_action.inner);

        egui::Panel::bottom("status_bar")
            .resizable(false)
            .show(ui, |ui| {
                show_status_bar(
                    ui,
                    &compositor_tel,
                    &telemetry,
                    self.hotkeys.status(),
                    &self.ws_server.status_label(),
                );
            });

        let pre_dock_project = self.project.clone();
        let has_last_clip = self.last_saved_clip.is_some();
        let bottom_action = egui::Panel::bottom("studio_dock")
            .resizable(true)
            .min_size(225.0)
            .show(ui, |ui| {
                show_bottom_dock(
                    ui,
                    &mut self.project,
                    &self.capture_snapshot,
                    &self.audio_manager,
                    &telemetry,
                    &self.discovered_shaders,
                    &self.shader_errors,
                    &mut self.selected_item_id,
                    &mut self.new_scene_name,
                    has_last_clip,
                )
            });
        if self.project != pre_dock_project && self.inspector_snapshot.is_none() {
            self.inspector_snapshot = Some(pre_dock_project);
        }
        self.apply_action(bottom_action.inner);

        if self.show_inspector && self.project.ui_mode == UiMode::Advanced {
            let pre_insp_project = self.project.clone();
            let inspector_action = egui::Panel::right("source_inspector")
                .resizable(true)
                .default_size(270.0)
                .show(ui, |ui| {
                    show_source_inspector(
                        ui,
                        &mut self.project,
                        &self.size_lookup,
                        &self.capture_snapshot,
                        &self.shader_errors,
                        &self.discovered_shaders,
                        self.selected_item_id,
                    )
                });
            if self.project != pre_insp_project && self.inspector_snapshot.is_none() {
                self.inspector_snapshot = Some(pre_insp_project);
            }
            self.apply_action(inspector_action.inner);
        }

        let webcam_action = show_webcam_picker_modal(&ctx, &mut self.webcam_picker);
        self.apply_action(webcam_action);

        let audio_action = show_audio_picker_modal(&ctx, &mut self.audio_picker);
        self.apply_action(audio_action);

        let outputs_active =
            telemetry.record_active || telemetry.stream_active || telemetry.replay_active;
        if self.project.ui_mode == UiMode::Advanced {
            let pre_settings_project = self.project.clone();
            let settings_action = show_settings_modal(
                &ctx,
                &mut self.project,
                &mut self.settings_modal,
                &self.discovered_shaders,
                &self.shader_errors,
                self.hotkeys.status(),
                outputs_active,
            );
            if self.project != pre_settings_project && self.inspector_snapshot.is_none() {
                self.inspector_snapshot = Some(pre_settings_project);
            }
            self.apply_action(settings_action);

            let pre_macros_project = self.project.clone();
            let macro_action = show_macros_modal(&ctx, &mut self.project, &mut self.macros_modal);
            if self.project != pre_macros_project && self.inspector_snapshot.is_none() {
                self.inspector_snapshot = Some(pre_macros_project);
            }
            self.apply_action(macro_action);
        }

        let trim_action = show_trim_modal(&ctx, &mut self.trim_modal);
        self.apply_action(trim_action);

        show_about_modal(&ctx, &mut self.about_open, &self.logo_texture);

        if !pointer_down
            && let Some(snap) = self.inspector_snapshot.take()
            && snap != self.project
        {
            self.history
                .record("Modifier paramètres / propriétés", snap);
        }

        let mut pending_canvas_action = CanvasAction::None;
        let mut studio_transition_clicked = false;
        let mut multiview_switch_scene: Option<SceneId> = None;
        let was_dragging = self.drag_state.is_some();
        let pre_drag_project = if !was_dragging {
            Some(self.project.clone())
        } else {
            None
        };
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(ui.style()).fill(egui::Color32::from_rgb(13, 16, 22)))
            .show(ui, |ui| {
                let canvas = self.project.canvas;
                if self.multiview_open {
                    let active_prog = self.program_scene_id.or(self.project.active_scene_id);
                    multiview_switch_scene = show_multiview_grid(
                        ui,
                        &self.project,
                        &self.multiview_textures,
                        active_prog,
                    );
                } else if self.studio_mode && self.project.ui_mode == UiMode::Advanced {
                    let avail = ui.available_rect_before_wrap();
                    let center_w = 112.0_f32;
                    let half_w = ((avail.width() - center_w) * 0.5).max(160.0);
                    let preview_rect =
                        egui::Rect::from_min_size(avail.min, egui::vec2(half_w, avail.height()));
                    let mid_rect = egui::Rect::from_min_size(
                        egui::pos2(preview_rect.right(), avail.top()),
                        egui::vec2(center_w, avail.height()),
                    );
                    let program_rect = egui::Rect::from_min_size(
                        egui::pos2(mid_rect.right(), avail.top()),
                        egui::vec2(half_w, avail.height()),
                    );

                    ui.scope_builder(egui::UiBuilder::new().max_rect(preview_rect), |ui| {
                        ui.vertical_centered(|ui| {
                            ui.colored_label(
                                egui::Color32::from_rgb(56, 189, 248),
                                format!("APERÇU (PREVIEW) : {preview_name}"),
                            );
                        });
                        if let Some(scene) = self.project.active_scene_mut() {
                            pending_canvas_action = show_canvas_preview(
                                ui,
                                &canvas,
                                scene,
                                &self.size_lookup,
                                self.preview_texture_id,
                                &mut self.selected_item_id,
                                &mut self.drag_state,
                            );
                        }
                    });

                    ui.scope_builder(egui::UiBuilder::new().max_rect(mid_rect), |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space((avail.height() * 0.38).max(16.0));
                            let btn =
                                egui::Button::new(egui::RichText::new("Transition ➡").strong())
                                    .fill(egui::Color32::from_rgb(14, 116, 144));
                            if ui.add_sized([96.0, 36.0], btn).clicked() {
                                studio_transition_clicked = true;
                            }
                            ui.add_space(6.0);
                            let tr_label = if matches!(
                                self.project.transition.kind,
                                vexs_core::TransitionKind::Cut
                            ) {
                                "Coupure".to_owned()
                            } else {
                                format!(
                                    "{} ({} ms)",
                                    self.project.transition.kind.display_name(),
                                    self.project.transition.duration_ms
                                )
                            };
                            ui.small(tr_label);
                        });
                    });

                    ui.scope_builder(egui::UiBuilder::new().max_rect(program_rect), |ui| {
                        ui.vertical_centered(|ui| {
                            ui.colored_label(
                                egui::Color32::from_rgb(248, 113, 113),
                                format!("PROGRAMME (LIVE) : {program_name}"),
                            );
                        });
                        show_program_monitor(ui, &canvas, self.canvas_texture_id);
                    });
                } else if let Some(scene) = self.project.active_scene_mut() {
                    pending_canvas_action = show_canvas_preview(
                        ui,
                        &canvas,
                        scene,
                        &self.size_lookup,
                        self.canvas_texture_id,
                        &mut self.selected_item_id,
                        &mut self.drag_state,
                    );
                }
            });

        if !was_dragging && self.drag_state.is_some() {
            self.drag_snapshot = pre_drag_project;
        } else if was_dragging
            && self.drag_state.is_none()
            && let Some(before) = self.drag_snapshot.take()
            && before != self.project
        {
            self.history.record("Transformation sur le canevas", before);
        }

        if let Some(scene_id) = multiview_switch_scene {
            self.apply_action(UiAction::SwitchScene(scene_id));
        }

        if studio_transition_clicked {
            self.apply_action(UiAction::TriggerStudioTransition);
        }

        match pending_canvas_action {
            CanvasAction::None => {}
            CanvasAction::FitToCanvas(id) => self.apply_action(UiAction::FitSourceToCanvas(id)),
            CanvasAction::CenterInCanvas(id) => {
                self.apply_action(UiAction::CenterSourceInCanvas(id));
            }
            CanvasAction::ResetTransform(id) => {
                self.apply_action(UiAction::ResetSourceTransform(id));
            }
            CanvasAction::MoveForward(id) => self.apply_action(UiAction::MoveSourceForward(id)),
            CanvasAction::MoveBackward(id) => self.apply_action(UiAction::MoveSourceBackward(id)),
            CanvasAction::Remove(id) => self.apply_action(UiAction::RemoveSource(id)),
        }
    }

    fn on_exit(&mut self) {
        if let Err(err) = self.project.save_default_session() {
            warn!(error = %err, "failed to save session.toml on exit");
        }
        self.ws_server.shutdown();
        self.render_worker.detach_output();
        self.shutdown_all_outputs();
        self.render_worker.shutdown();
        if let Some(tray) = self.tray.as_mut() {
            tray.shutdown();
        }
        self.audio_manager.shutdown();
    }
}

fn create_ui_preview_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let w = width.max(2);
    let h = height.max(2);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OUTPUT_TEXTURE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn upload_frame_to_ui_texture(
    render_state: &eframe::egui_wgpu::RenderState,
    label: &str,
    texture: &mut wgpu::Texture,
    size: &mut [u32; 2],
    texture_id: egui::TextureId,
    frame: &ReadbackFrame,
) {
    if frame.width < 2 || frame.height < 2 {
        return;
    }
    let expected_bytes = (frame.width as usize)
        .saturating_mul(frame.height as usize)
        .saturating_mul(4);
    if frame.data.len() < expected_bytes {
        return;
    }
    if *size != [frame.width, frame.height] {
        let (new_tex, new_view) =
            create_ui_preview_texture(&render_state.device, label, frame.width, frame.height);
        render_state
            .renderer
            .write()
            .update_egui_texture_from_wgpu_texture(
                &render_state.device,
                &new_view,
                wgpu::FilterMode::Linear,
                texture_id,
            );
        *texture = new_tex;
        *size = [frame.width, frame.height];
    }
    render_state.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &frame.data[..expected_bytes],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(frame.width.saturating_mul(4)),
            rows_per_image: Some(frame.height),
        },
        wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        },
    );
}
