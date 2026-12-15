//! Top-level `eframe::App` state and event handling for MantisStudio.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use eframe::egui;
use mantis_compositor::{AsyncFrameReadback, Compositor};
use mantis_core::{
    AudioChannelConfig, AudioSourceKind, CommandHistory, SceneId, SceneItem, ScreenCaptureTarget,
    SourceId, SourceKind, StudioProject, UiMode,
};
use mantis_encoder::{
    EncodedVideoInput, OutputSession, OutputSessionConfig, SessionTelemetry,
    probe_media_duration_secs, trim_media_lossless,
};
use mantis_platform::{
    SystemTrayHandle, TrayAction, list_audio_sources, list_webcams, spawn_system_tray,
};
use tracing::{error, warn};

use crate::audio_manager::AudioManager;
use crate::canvas_view::{
    CanvasAction, CanvasDragState, show_canvas_preview, show_multiview_grid, show_program_monitor,
};
use crate::capture_manager::CaptureManager;
use crate::hotkeys::HotkeyService;
use crate::logo::StudioLogo;
use crate::media_manager::MediaManager;
use crate::panels::{
    AudioPickerState, SettingsModalState, TrimModalState, UiAction, WebcamPickerState,
    build_image_item, configure_studio_style, show_about_modal, show_audio_picker_modal,
    show_bottom_dock, show_settings_modal, show_source_inspector, show_status_bar, show_top_bar,
    show_trim_modal, show_webcam_picker_modal,
};
use crate::websocket::{
    DEFAULT_WS_BIND_ADDR, StudioWsSnapshot, WsApiServer, WsCommandKind, WsSceneInfo,
};

struct ActiveOutputSession {
    session: OutputSession,
    started_at: Instant,
    next_schedule: Instant,
    frame_interval: Duration,
}

/// Main GUI application managing project state, GPU compositor, and user interactions.
pub struct MantisApp {
    project: StudioProject,
    compositor: Compositor,
    capture_manager: CaptureManager,
    media_manager: MediaManager,
    audio_manager: AudioManager,
    hotkeys: HotkeyService,
    ws_server: WsApiServer,
    tray: Option<Box<dyn SystemTrayHandle>>,
    window_hidden: bool,
    last_autosave: Instant,
    readback: AsyncFrameReadback,
    output_session: Option<ActiveOutputSession>,
    canvas_texture_id: egui::TextureId,
    preview_texture_id: egui::TextureId,
    logo_texture: egui::TextureHandle,
    about_open: bool,
    multiview_textures: HashMap<SceneId, egui::TextureId>,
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
    pending_transition: bool,
    last_replay_duration_secs: u32,
    webcam_picker: WebcamPickerState,
    audio_picker: AudioPickerState,
    settings_modal: SettingsModalState,
    trim_modal: TrimModalState,
}

impl MantisApp {
    /// Initializes the `wgpu` compositor and registers its off-screen texture with `egui-wgpu`.
    pub fn new(cc: &eframe::CreationContext<'_>, logo: &StudioLogo) -> Result<Self> {
        configure_studio_style(&cc.egui_ctx);
        let logo_texture = logo.register_egui_texture(&cc.egui_ctx);

        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .context("eframe must be initialized with the wgpu backend")?;

        let (project, restored_msg) = match StudioProject::load_default_session() {
            Ok(Some(restored)) => (restored, Some(("Session restaurée".to_owned(), false))),
            Ok(None) => (StudioProject::new("MantisStudio Project"), None),
            Err(err) => {
                warn!(error = %err, "failed to load auto-saved session.toml; starting fresh");
                (StudioProject::new("MantisStudio Project"), None)
            }
        };

        let compositor =
            Compositor::new(&render_state.device, &render_state.queue, &project.canvas)
                .context("failed to initialize GPU compositor")?;

        let canvas_texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            compositor.output_view(),
            wgpu::FilterMode::Linear,
        );
        let preview_texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            compositor.preview_view(),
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

        Ok(Self {
            project,
            compositor,
            capture_manager: CaptureManager::new(),
            media_manager: MediaManager::default(),
            audio_manager,
            hotkeys,
            ws_server,
            tray,
            window_hidden: false,
            last_autosave: Instant::now(),
            readback: AsyncFrameReadback::new(3),
            output_session: None,
            canvas_texture_id,
            preview_texture_id,
            logo_texture,
            about_open: false,
            multiview_textures: HashMap::new(),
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
            pending_transition: false,
            last_replay_duration_secs: initial_replay_secs,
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
        self.output_session = Some(ActiveOutputSession {
            session,
            started_at: now,
            next_schedule: now,
            frame_interval: Duration::from_secs_f64(1.0 / fps),
        });
        Ok(())
    }

    fn teardown_session_if_idle(&mut self) {
        let should_stop = self.output_session.as_ref().is_some_and(|active| {
            let tel = active.session.telemetry();
            !tel.record_active && !tel.stream_active && !tel.replay_active
        });
        if should_stop {
            if let Some(mut active) = self.output_session.take() {
                active.session.shutdown();
            }
            self.audio_manager
                .detach_recorder(&self.project.audio.channels);
        }
    }

    fn shutdown_all_outputs(&mut self) {
        if let Some(mut active) = self.output_session.take() {
            active.session.shutdown();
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
        let output_path = self.unique_output_path("mantis");
        let audio_bitrate = self.project.recording.audio_bitrate_kbps;
        let extra = if self.project.recording.multitrack_audio {
            self.audio_manager
                .attach_recorder(&self.project.audio.channels, true)
                .map_or_else(|_| Vec::new(), |(_, e)| e)
        } else {
            Vec::new()
        };

        let Some(active) = self.output_session.as_ref() else {
            return;
        };
        match active
            .session
            .start_recording(output_path.clone(), audio_bitrate, extra)
        {
            Ok(()) => {
                let enc = active.session.active_encoder().display_label();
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
        let Some(active) = self.output_session.as_ref() else {
            return;
        };
        let res = active.session.stop_recording();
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
        let Some(active) = self.output_session.as_ref() else {
            return;
        };
        match active.session.start_streaming(
            self.project.streaming.protocol,
            self.project.streaming.server_url.clone(),
            self.project.streaming.stream_key.clone(),
        ) {
            Ok(()) => {
                let enc = active.session.active_encoder().display_label();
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
        let Some(active) = self.output_session.as_ref() else {
            return;
        };
        let res = active.session.stop_streaming();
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
            .is_some_and(|a| a.session.telemetry().replay_active);
        if currently_active {
            if let Some(active) = self.output_session.as_ref() {
                let _ = active
                    .session
                    .set_replay_buffer(false, self.project.replay.duration_secs);
            }
            self.teardown_session_if_idle();
            self.set_status("Replay Buffer arrêté", false);
        } else {
            if let Err(err) = self.ensure_output_session(false) {
                self.set_status(err, true);
                return;
            }
            if let Some(active) = self.output_session.as_ref() {
                match active
                    .session
                    .set_replay_buffer(true, self.project.replay.duration_secs)
                {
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
        let Some(active) = self.output_session.as_ref() else {
            self.set_status("Démarrez d'abord le Replay Buffer", true);
            return;
        };
        if !active.session.telemetry().replay_active {
            self.set_status("Le Replay Buffer n'est pas actif", true);
            return;
        }
        let path = self.unique_output_path("replay");
        match active.session.save_replay(path) {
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
        self.pending_transition = false;
        if self.project.ui_mode == UiMode::Simple {
            self.studio_mode = false;
        }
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
                self.capture_manager.restart(id);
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
                        text: "MantisStudio".to_owned(),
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
                self.media_manager.restart(id);
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                    && let SourceKind::MediaFile { playing, .. } = &mut item.kind
                {
                    *playing = true;
                }
            }
            UiAction::SaveProjectDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Projet MantisStudio (TOML)", &["toml"])
                    .set_file_name("mantis_project.toml")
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
                    .add_filter("Projet MantisStudio (TOML)", &["toml"])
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
                let changed = self.project.active_scene().map(|s| s.id) != Some(id);
                if let Err(err) = self.project.set_active_scene(id) {
                    self.set_status(format!("Erreur scène : {err}"), true);
                } else {
                    if !self.studio_mode {
                        self.program_scene_id = Some(id);
                        if changed {
                            self.pending_transition = true;
                        }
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
                    let nat = self.compositor.item_natural_size(item);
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
                    let nat = self.compositor.item_natural_size(item);
                    item.transform.center_in_canvas(nat, canvas_size);
                    self.history.record("Centrer source", before);
                }
            }
            UiAction::ResetSourceTransform(id) => {
                let before = self.project.clone();
                if let Some(scene) = self.project.active_scene_mut()
                    && let Some(item) = scene.find_item_mut(id)
                {
                    item.transform = mantis_core::Transform2D::default();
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
                    .is_some_and(|a| a.session.telemetry().record_active);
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
                    .is_some_and(|a| a.session.telemetry().stream_active);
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
                    self.program_scene_id = Some(preview_id);
                    self.pending_transition = true;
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
                if let Some(active) = self.output_session.as_ref() {
                    let next_idx = active.session.telemetry().chapter_count + 1;
                    match active
                        .session
                        .add_chapter_marker(format!("Chapitre {next_idx}"))
                    {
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

    fn sync_and_render_canvas(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(render_state) = frame.wgpu_render_state() else {
            return;
        };

        let canvas = self.project.canvas;
        let prev_output_size = self.compositor.output_size();
        let mut status_err: Option<String> = None;

        let load_errors = self.compositor.sync_all_scenes_resources(
            &render_state.device,
            &render_state.queue,
            &self.project.scenes,
        );
        if let Some((_id, first_err)) = load_errors.first() {
            status_err = Some(format!("Erreur ressource : {first_err}"));
        }

        let cap_tick = self.capture_manager.tick_scenes(
            &mut self.project.scenes,
            &mut self.compositor,
            &render_state.device,
            &render_state.queue,
        );
        let (media_frame, media_playing, media_ready, media_err) = self.media_manager.tick_scenes(
            &self.project.scenes,
            &mut self.compositor,
            &render_state.device,
            &render_state.queue,
        );
        let has_live_captures = cap_tick.has_live_captures || media_playing;
        let received_any_frame = cap_tick.received_any_frame || media_frame;
        self.pending_fit_ids.extend(cap_tick.newly_ready_sources);
        self.pending_fit_ids.extend(media_ready);
        if status_err.is_none() {
            status_err = cap_tick.error_message.or(media_err);
        }

        if let Some(audio_err) = self
            .audio_manager
            .sync_channels(&self.project.audio, &mut self.media_manager)
            && self.status_message.is_none()
        {
            self.set_status(audio_err, true);
        }

        // Fit newly added oversized images/streams/media across active scene.
        let canvas_w = canvas.width as f32;
        let canvas_h = canvas.height as f32;
        if let Some(scene) = self.project.active_scene_mut() {
            for pending_id in self.pending_fit_ids.drain(..) {
                if let Some(item) = scene.find_item_mut(pending_id) {
                    let nat = self.compositor.item_natural_size(item);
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

        if self.pending_transition {
            self.pending_transition = false;
            self.compositor.trigger_transition(
                &render_state.device,
                &render_state.queue,
                self.project.transition,
            );
        }

        let program_id = self
            .program_scene_id
            .filter(|id| self.project.scenes.iter().any(|s| s.id == *id))
            .or(self.project.active_scene_id);
        let preview_id = if self.studio_mode && self.project.ui_mode == UiMode::Advanced {
            self.project.active_scene_id
        } else {
            None
        };

        if let Some(prog_id) = program_id
            && let Err(err) = self.compositor.render_studio_frame_with_multiview(
                &render_state.device,
                &render_state.queue,
                &canvas,
                &self.project.scenes,
                prog_id,
                preview_id,
                self.multiview_open,
            )
        {
            error!(error = %err, "compositor render failed");
            status_err = Some(format!("Erreur rendu GPU : {err}"));
        }

        if self.multiview_open {
            let mut renderer = render_state.renderer.write();
            let active_scene_ids: std::collections::HashSet<SceneId> =
                self.project.scenes.iter().map(|s| s.id).collect();
            self.multiview_textures.retain(|id, tex_id| {
                if active_scene_ids.contains(id) {
                    true
                } else {
                    renderer.free_texture(tex_id);
                    false
                }
            });
            for scene in &self.project.scenes {
                if let Some(view) = self.compositor.multiview_view(scene.id)
                    && !self.multiview_textures.contains_key(&scene.id)
                {
                    let tid = renderer.register_native_texture(
                        &render_state.device,
                        view,
                        wgpu::FilterMode::Linear,
                    );
                    self.multiview_textures.insert(scene.id, tid);
                }
            }
        }

        // Update replay buffer window duration live if adjusted in Settings.
        if self.project.replay.duration_secs != self.last_replay_duration_secs {
            self.last_replay_duration_secs = self.project.replay.duration_secs;
            if let Some(active) = self.output_session.as_ref()
                && active.session.telemetry().replay_active
            {
                let _ = active
                    .session
                    .set_replay_buffer(true, self.project.replay.duration_secs);
            }
        }

        // Non-blocking async GPU readback for the shared FFmpeg encode pipeline.
        let mut session_active = false;
        let mut record_err: Option<String> = None;
        let mut stream_err: Option<String> = None;
        if let Some(active) = self.output_session.as_mut() {
            session_active = true;
            while let Some(done_frame) = self.readback.try_collect_frame(&render_state.device) {
                let _pushed = active.session.try_push_video_frame(EncodedVideoInput {
                    width: done_frame.width,
                    height: done_frame.height,
                    timestamp_ns: done_frame.timestamp_ns,
                    rgba: done_frame.rgba,
                });
            }

            let now = Instant::now();
            if now >= active.next_schedule {
                let [w, h] = self.compositor.output_size();
                let ts_ns = active.started_at.elapsed().as_nanos() as u64;
                if self.readback.schedule_copy(
                    &render_state.device,
                    &render_state.queue,
                    self.compositor.output_texture(),
                    w,
                    h,
                    ts_ns,
                ) {
                    active.next_schedule += active.frame_interval;
                    if now > active.next_schedule + active.frame_interval {
                        active.next_schedule = now + active.frame_interval;
                    }
                }
            }

            let tel = active.session.telemetry();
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

        if let Some(err_msg) = status_err {
            self.set_status(err_msg, true);
        }

        if self.compositor.output_size() != prev_output_size {
            let mut renderer = render_state.renderer.write();
            renderer.update_egui_texture_from_wgpu_texture(
                &render_state.device,
                self.compositor.output_view(),
                wgpu::FilterMode::Linear,
                self.canvas_texture_id,
            );
            renderer.update_egui_texture_from_wgpu_texture(
                &render_state.device,
                self.compositor.preview_view(),
                wgpu::FilterMode::Linear,
                self.preview_texture_id,
            );
        }

        let has_watched_text = self
            .project
            .active_scene()
            .is_some_and(|s| self.compositor.has_watched_text_sources(s));

        if self.last_autosave.elapsed() >= Duration::from_secs(30) {
            self.last_autosave = Instant::now();
            if let Err(err) = self.project.save_default_session() {
                warn!(error = %err, "periodic session auto-save failed");
            }
        }

        if received_any_frame || self.compositor.is_transitioning() || self.multiview_open {
            ctx.request_repaint();
        } else if has_live_captures || session_active {
            ctx.request_repaint_after(Duration::from_millis(8));
        } else if !self.project.audio.channels.is_empty() {
            // Keep vu-meters smooth at ~60 FPS when audio channels are present.
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if has_watched_text {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}

impl eframe::App for MantisApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_dropped_files(&ctx);
        self.handle_keyboard_shortcuts(&ctx);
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
                            let _ = self.project.set_active_scene(id);
                            self.program_scene_id = Some(id);
                            self.pending_transition = true;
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
                        .is_some_and(|a| a.session.telemetry().replay_active);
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
                        .is_some_and(|a| a.session.telemetry().record_active);
                    Ok(serde_json::json!({ "recordingActive": active }))
                }
                WsCommandKind::ToggleStream => {
                    self.apply_action(UiAction::ToggleStream);
                    let active = self
                        .output_session
                        .as_ref()
                        .is_some_and(|a| a.session.telemetry().stream_active);
                    Ok(serde_json::json!({ "streamingActive": active }))
                }
            };
            let _ = cmd.reply_tx.send(reply);
        }

        self.sync_and_render_canvas(&ctx, frame);

        let telemetry: SessionTelemetry = self
            .output_session
            .as_ref()
            .map_or_else(SessionTelemetry::default, |active| {
                active.session.telemetry()
            });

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
                    self.compositor.measured_fps(),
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
                    &self.capture_manager,
                    &self.audio_manager,
                    &telemetry,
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
                        &self.compositor,
                        &self.capture_manager,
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
                self.hotkeys.status(),
                outputs_active,
            );
            if self.project != pre_settings_project && self.inspector_snapshot.is_none() {
                self.inspector_snapshot = Some(pre_settings_project);
            }
            self.apply_action(settings_action);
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
                                &self.compositor,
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
                            let tr_label = match self.project.transition.kind {
                                mantis_core::TransitionKind::Cut => "Coupure".to_owned(),
                                mantis_core::TransitionKind::Crossfade => {
                                    format!("Fondu {} ms", self.project.transition.duration_ms)
                                }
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
                        &self.compositor,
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
        self.shutdown_all_outputs();
        if let Some(tray) = self.tray.as_mut() {
            tray.shutdown();
        }
        self.media_manager.stop_all();
        self.capture_manager.stop_all();
        self.audio_manager.shutdown();
    }
}
