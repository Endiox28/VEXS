//! Studio UI panels (top bar, source inspector, bottom dock: Scenes, Sources, Audio Mixer, Controls).

use std::collections::HashMap;
use std::path::PathBuf;

use eframe::egui;
use vexs_audio::{MeterSnapshot, linear_to_db};
use vexs_core::{
    AudioChannelId, AudioSourceKind, CommandHistory, EncodingPreset, MAX_REPLAY_DURATION_SECS,
    MIN_REPLAY_DURATION_SECS, MacroId, RecordingContainer, SceneId, SceneItem, SourceId,
    SourceKind, StreamProtocol, StudioProject, Transform2D, UiMode, VideoEncoderPreference,
    VideoFilter,
};
use vexs_encoder::SessionTelemetry;
use vexs_platform::{AudioDeviceInfo, AudioDeviceKind, CaptureState, VideoDeviceInfo};

use crate::audio_manager::AudioManager;
use crate::capture_manager::CaptureSnapshot;
use crate::hotkeys::HotkeyStatus;
use crate::render_worker::{CompositorTelemetry, SourceSizeLookup};
use crate::studio_panels::{
    render_advanced_transition_editor, render_filter_stack_editor, render_transition_quick_picker,
};

/// State for the quick lossless trim modal (`remux` without re-encoding).
#[derive(Debug, Default)]
pub struct TrimModalState {
    pub open: bool,
    pub source_path: Option<PathBuf>,
    pub duration_secs: f64,
    pub start_secs: f64,
    pub end_secs: f64,
    pub status: Option<(String, bool)>,
}

/// State for the studio settings modal (Transitions, Replay Buffer, RTMP/SRT Streaming).
#[derive(Debug, Default)]
pub struct SettingsModalState {
    pub open: bool,
    pub reveal_stream_key: bool,
    pub hotkey_draft: String,
}

/// State for the PipeWire audio source selection modal.
#[derive(Debug, Default)]
pub struct AudioPickerState {
    pub open: bool,
    pub devices: Vec<AudioDeviceInfo>,
    pub custom_app_name: String,
    pub error: Option<String>,
}

/// State for the V4L2 webcam selection modal.
#[derive(Debug, Default)]
pub struct WebcamPickerState {
    pub open: bool,
    pub devices: Vec<VideoDeviceInfo>,
    pub selected_index: usize,
    pub resolution_preset: usize,
    pub fps: u32,
    pub error: Option<String>,
}

impl WebcamPickerState {
    pub const PRESETS: [(u32, u32, &'static str); 3] = [
        (1920, 1080, "1920×1080 (Full HD)"),
        (1280, 720, "1280×720 (HD)"),
        (640, 480, "640×480 (SD)"),
    ];
}

/// Applies VEXS's cohesive dark studio theme and spacing defaults.
pub fn configure_studio_style(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = egui::Margin::same(12);

    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = egui::Color32::from_rgb(18, 21, 28);
    visuals.window_fill = egui::Color32::from_rgb(22, 26, 34);
    visuals.extreme_bg_color = egui::Color32::from_rgb(12, 14, 19);
    visuals.faint_bg_color = egui::Color32::from_rgb(26, 31, 41);
    visuals.window_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(48, 56, 70));
    visuals.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(44, 51, 64));
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(33, 39, 50);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(45, 54, 70);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(56, 70, 92);
    visuals.selection.bg_fill = egui::Color32::from_rgb(14, 116, 144);
    visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 189, 248));

    style.visuals = visuals;
    ctx.set_global_style(style);
}

/// Actions requested by UI panels and handled by [`crate::app::VexsApp`].
pub enum UiAction {
    None,
    AddImageFromDialog,
    AddScreenCapture,
    OpenWebcamPicker,
    RefreshWebcams,
    AddWebcam {
        device: VideoDeviceInfo,
        width: u32,
        height: u32,
        fps: u32,
    },
    RepickScreenCapture(SourceId),
    AddColorSource,
    AddFrameSource,
    AddTextSource,
    AddNestedScene(SceneId),
    AddMediaFileFromDialog,
    RestartMedia(SourceId),
    PickTextFile(SourceId),
    SaveProjectDialog,
    LoadProjectDialog,
    RemoveScene(vexs_core::SceneId),
    SwitchScene(vexs_core::SceneId),
    AddScene(String),
    RemoveSource(SourceId),
    MoveSourceForward(SourceId),
    MoveSourceBackward(SourceId),
    FitSourceToCanvas(SourceId),
    CenterSourceInCanvas(SourceId),
    ResetSourceTransform(SourceId),
    OpenAudioPicker,
    RefreshAudioSources,
    AddAudioSource {
        name: String,
        kind: AudioSourceKind,
    },
    RemoveAudioTrack(AudioChannelId),
    RetryFailedAudioTracks,
    ToggleRecording,
    ToggleStream,
    ToggleReplayBuffer,
    SaveReplay,
    ToggleStudioMode,
    TriggerStudioTransition,
    ToggleUiMode,
    ToggleMultiview,
    Undo,
    Redo,
    CreateGroupFromSelected,
    AssignToGroup(SourceId, Option<SourceId>),
    UngroupFolder(SourceId),
    AddChapterMarker,
    OpenTrimLastClip,
    ExecuteTrim {
        src: PathBuf,
        start_secs: f64,
        end_secs: f64,
    },
    OpenSettings,
    OpenAbout,
    OpenMacros,
    RunMacro(MacroId),
    PickLumaMatteMask,
    ClearLumaMatteMask,
    PickTransitionShader,
    OpenTransitionsFolder,
    RefreshTransitionShaders,
    PickCustomFilterShader {
        item_id: Option<SourceId>,
        filter_idx: usize,
    },
    TestTransition,
    ApplyReplayHotkey(String),
    ApplyEncodingPreset(EncodingPreset),
    ChooseRecordingDir,
}

/// Top toolbar showing logo, project title, undo/redo, animated REC/LIVE indicators, mode switches, and shortcuts.
#[allow(clippy::too_many_arguments)]
pub fn show_top_bar(
    ui: &mut egui::Ui,
    project: &StudioProject,
    history: &CommandHistory,
    telemetry: &SessionTelemetry,
    logo_tex: &egui::TextureHandle,
    studio_mode: bool,
    multiview_open: bool,
    show_inspector: &mut bool,
    status_message: &Option<(String, bool)>,
) -> UiAction {
    let mut action = UiAction::None;

    ui.horizontal_wrapped(|ui| {
        let logo_resp = ui
            .add(
                egui::Image::new(egui::load::SizedTexture::new(
                    logo_tex.id(),
                    egui::vec2(24.0, 24.0),
                ))
                .corner_radius(4.0)
                .sense(egui::Sense::click()),
            )
            .on_hover_text("À propos de VEXS — Video Engine & eXchange Studio");
        if logo_resp.clicked() {
            action = UiAction::OpenAbout;
        }
        ui.strong(
            egui::RichText::new("VEXS")
                .size(15.0)
                .color(egui::Color32::from_rgb(52, 211, 153)),
        );
        ui.separator();
        ui.label(format!(
            "{}  |  {}×{} @ {}/{} fps",
            project.name,
            project.canvas.width,
            project.canvas.height,
            project.canvas.fps_num,
            project.canvas.fps_den
        ));
        ui.separator();

        let undo_tip = history.undo_label().map_or_else(
            || "Rien à annuler (Ctrl+Z)".to_owned(),
            |lbl| format!("Annuler : {lbl} (Ctrl+Z)"),
        );
        if ui
            .add_enabled(history.can_undo(), egui::Button::new("↶ Annuler"))
            .on_hover_text(undo_tip)
            .clicked()
        {
            action = UiAction::Undo;
        }
        let redo_tip = history.redo_label().map_or_else(
            || "Rien à rétablir (Ctrl+Y)".to_owned(),
            |lbl| format!("Rétablir : {lbl} (Ctrl+Y)"),
        );
        if ui
            .add_enabled(history.can_redo(), egui::Button::new("↷ Rétablir"))
            .on_hover_text(redo_tip)
            .clicked()
        {
            action = UiAction::Redo;
        }

        let time_s = ui.input(|i| i.time);
        let pulse = (time_s * 3.5).sin() * 0.5 + 0.5;

        if telemetry.record_active {
            let secs = telemetry.record_elapsed.as_secs();
            let alpha = (145.0 + 110.0 * pulse) as u8;
            let dot_color = egui::Color32::from_rgba_unmultiplied(239, 68, 68, alpha);
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(69, 18, 24))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(185, 28, 28)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(dot_color, "●");
                        ui.colored_label(
                            egui::Color32::from_rgb(254, 202, 202),
                            format!("REC {:02}:{:02}", secs / 60, secs % 60),
                        );
                    });
                });
        }

        if telemetry.stream_active {
            let secs = telemetry.stream_elapsed.as_secs();
            let alpha = (145.0 + 110.0 * pulse) as u8;
            let dot_color = egui::Color32::from_rgba_unmultiplied(192, 132, 252, alpha);
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(54, 22, 82))
                .stroke(egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgb(147, 51, 234),
                ))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(dot_color, "●");
                        ui.colored_label(
                            egui::Color32::from_rgb(233, 213, 255),
                            format!("LIVE {:02}:{:02}", secs / 60, secs % 60),
                        );
                    });
                });
        }

        ui.separator();

        let is_simple = project.ui_mode == UiMode::Simple;
        if ui.button("Enregistrer (.toml)").clicked() {
            action = UiAction::SaveProjectDialog;
        }
        if ui.button("Ouvrir (.toml)").clicked() {
            action = UiAction::LoadProjectDialog;
        }
        if ui
            .button("À propos")
            .on_hover_text("Version, licence et dépôt VEXS (Video Engine & eXchange Studio)")
            .clicked()
        {
            action = UiAction::OpenAbout;
        }
        if !is_simple
            && ui
                .button("⚡ Macros")
                .on_hover_text("Automatisations de scènes, raccourcis et séquences d'actions")
                .clicked()
        {
            action = UiAction::OpenMacros;
        }
        if !is_simple && ui.button("Paramètres").clicked() {
            action = UiAction::OpenSettings;
        }
        let ui_mode_btn = if is_simple {
            egui::Button::new("Mode : Simple").fill(egui::Color32::from_rgb(20, 83, 45))
        } else {
            egui::Button::new("Mode : Avancé")
        };
        if ui
            .add(ui_mode_btn)
            .on_hover_text(
                "Basculer entre l'interface épurée (Simple) et les contrôles complets (Avancé)",
            )
            .clicked()
        {
            action = UiAction::ToggleUiMode;
        }
        let mut mv_flag = multiview_open;
        if ui
            .toggle_value(&mut mv_flag, "Multiview")
            .on_hover_text("Grille de vignettes temps réel pour changer de scène en 1 clic")
            .clicked()
        {
            action = UiAction::ToggleMultiview;
        }
        if !is_simple {
            let mut mode_flag = studio_mode;
            if ui
                .toggle_value(&mut mode_flag, "Mode Studio")
                .on_hover_text("Afficher Aperçu (Preview) et Programme (Live) côte à côte")
                .clicked()
            {
                action = UiAction::ToggleStudioMode;
            }
            ui.toggle_value(show_inspector, "Inspecteur");
        }

        if let Some((msg, is_error)) = status_message {
            ui.separator();
            let (fg, bg, stroke) = if *is_error {
                (
                    egui::Color32::from_rgb(254, 202, 202),
                    egui::Color32::from_rgb(69, 18, 24),
                    egui::Color32::from_rgb(185, 28, 28),
                )
            } else {
                (
                    egui::Color32::from_rgb(134, 239, 172),
                    egui::Color32::from_rgb(16, 56, 36),
                    egui::Color32::from_rgb(22, 163, 74),
                )
            };
            egui::Frame::new()
                .fill(bg)
                .stroke(egui::Stroke::new(1.0, stroke))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 2))
                .show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(msg).color(fg)).truncate())
                        .on_hover_text(msg);
                });
        }
    });

    action
}

/// Right-side property inspector for the currently selected source item.
pub fn show_source_inspector(
    ui: &mut egui::Ui,
    project: &mut StudioProject,
    size_lookup: &SourceSizeLookup,
    capture_snapshot: &CaptureSnapshot,
    shader_errors: &HashMap<PathBuf, String>,
    discovered_shaders: &[PathBuf],
    selected_item_id: Option<SourceId>,
) -> UiAction {
    let mut action = UiAction::None;
    ui.heading("Propriétés");
    ui.separator();

    ui.collapsing("Transition & Shaders (.wgsl)", |ui| {
        let tr_act = render_advanced_transition_editor(
            ui,
            &mut project.transition,
            discovered_shaders,
            shader_errors,
        );
        if !matches!(tr_act, UiAction::None) {
            action = tr_act;
        }
    });
    ui.separator();

    let Some(sel_id) = selected_item_id else {
        ui.label("Sélectionnez une source sur le canevas ou dans la liste pour modifier sa transformation.");
        if let Some(scene) = project.active_scene_mut() {
            ui.add_space(8.0);
            ui.collapsing("Filtres GPU (Scène active)", |ui| {
                let act = render_filter_stack_editor(
                    ui,
                    &mut scene.filters,
                    None,
                    shader_errors,
                    "scene_filters_empty",
                );
                if !matches!(act, UiAction::None) {
                    action = act;
                }
            });
        }
        return action;
    };

    let mut allowed_nested_scenes: Vec<(SceneId, String)> = Vec::new();
    if let Some(active_id) = project.active_scene_id {
        for candidate in &project.scenes {
            if !project.would_create_scene_cycle(active_id, candidate.id) {
                allowed_nested_scenes.push((candidate.id, candidate.name.clone()));
            }
        }
    }

    let Some(scene) = project.active_scene_mut() else {
        return action;
    };
    let Some(item) = scene.find_item_mut(sel_id) else {
        return action;
    };

    let natural = size_lookup.item_natural_size(item);

    ui.label(egui::RichText::new(&item.name).strong());
    match &item.kind {
        SourceKind::Image { path } => {
            ui.small(format!(
                "Image ({}×{} px): {}",
                natural[0] as u32,
                natural[1] as u32,
                path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("fichier")
            ));
        }
        SourceKind::Color { .. } => {
            ui.small("Source couleur unie");
        }
        SourceKind::Frame { size, .. } => {
            ui.small(format!("Cadre / Bordure ({}×{} px)", size[0], size[1]));
        }
        SourceKind::Text { .. } => {
            ui.small(format!(
                "Source Texte ({}×{} px)",
                natural[0] as u32, natural[1] as u32
            ));
        }
        SourceKind::NestedScene { scene_id } => {
            let child_name = allowed_nested_scenes
                .iter()
                .find(|(id, _)| id == scene_id)
                .map_or("Scène introuvable", |(_, name)| name.as_str());
            ui.small(format!("Scène imbriquée : {child_name}"));
        }
        SourceKind::MediaFile { path, .. } => {
            ui.small(format!(
                "Média ({}×{} px): {}",
                natural[0] as u32,
                natural[1] as u32,
                path.file_name().and_then(|n| n.to_str()).unwrap_or("vidéo")
            ));
        }
        SourceKind::ScreenCapture { restore_token, .. } => {
            let token_info = if restore_token.is_some() {
                "jeton mémorisé"
            } else {
                "sélection interactive"
            };
            ui.small(format!(
                "Capture écran/fenêtre ({}×{} px, {token_info})",
                natural[0] as u32, natural[1] as u32,
            ));
        }
        SourceKind::Webcam {
            device_index,
            device_name,
            preferred_fps,
            ..
        } => {
            ui.small(format!(
                "Webcam #{device_index} ({device_name}, {}×{} px @ {preferred_fps} fps)",
                natural[0] as u32, natural[1] as u32,
            ));
        }
        SourceKind::Group { expanded } => {
            let status = if *expanded { "déplié" } else { "plié" };
            ui.small(format!("Dossier / Groupe de sources ({status})"));
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Dissocier le dossier")
                    .on_hover_text(
                        "Sortir les sources du dossier tout en les conservant dans la scène",
                    )
                    .clicked()
                {
                    action = UiAction::UngroupFolder(sel_id);
                }
                if ui.button("Supprimer").clicked() {
                    action = UiAction::RemoveSource(sel_id);
                }
            });
            return action;
        }
    }

    if let Some(state) = capture_snapshot.state_for(sel_id) {
        let (status_txt, status_color) = format_capture_state(&state);
        ui.colored_label(status_color, format!("État : {status_txt}"));
    }
    if let Some(stats) = capture_snapshot.stats_for(sel_id)
        && stats.width > 0
        && stats.height > 0
    {
        let fmt = if stats.format_label.is_empty() {
            "N/A"
        } else {
            &stats.format_label
        };
        ui.small(format!(
            "Flux capteur : {fmt} — {}×{} @ {:.1} fps",
            stats.width, stats.height, stats.measured_fps
        ));
    }

    ui.add_space(6.0);
    egui::Grid::new("inspector_transform_grid")
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("Position X");
            ui.add(egui::DragValue::new(&mut item.transform.position[0]).speed(1.0));
            ui.end_row();

            ui.label("Position Y");
            ui.add(egui::DragValue::new(&mut item.transform.position[1]).speed(1.0));
            ui.end_row();

            ui.label("Échelle X");
            ui.add(
                egui::DragValue::new(&mut item.transform.scale[0])
                    .speed(0.01)
                    .range(0.02..=20.0),
            );
            ui.end_row();

            ui.label("Échelle Y");
            ui.add(
                egui::DragValue::new(&mut item.transform.scale[1])
                    .speed(0.01)
                    .range(0.02..=20.0),
            );
            ui.end_row();

            ui.label("Rotation (°)");
            ui.add(
                egui::DragValue::new(&mut item.transform.rotation_deg)
                    .speed(0.5)
                    .range(-360.0..=360.0),
            );
            ui.end_row();

            ui.label("Opacité");
            ui.add(egui::Slider::new(&mut item.transform.opacity, 0.0..=1.0));
            ui.end_row();
        });

    match &mut item.kind {
        SourceKind::Color { rgba } => {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Couleur");
                ui.color_edit_button_rgba_unmultiplied(rgba);
            });
        }
        SourceKind::Frame {
            rgba,
            size,
            border_thickness,
            corner_radius,
        } => {
            ui.add_space(6.0);
            egui::Grid::new("inspector_frame_grid")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Couleur cadre");
                    ui.color_edit_button_rgba_unmultiplied(rgba);
                    ui.end_row();

                    ui.label("Dimensions");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut size[0])
                                .speed(2.0)
                                .range(16..=3840),
                        );
                        ui.label("×");
                        ui.add(
                            egui::DragValue::new(&mut size[1])
                                .speed(2.0)
                                .range(16..=2160),
                        );
                    });
                    ui.end_row();

                    ui.label("Épaisseur (px)");
                    ui.add(
                        egui::DragValue::new(border_thickness)
                            .speed(0.5)
                            .range(1.0..=64.0),
                    );
                    ui.end_row();

                    ui.label("Arrondi (px)");
                    ui.add(
                        egui::DragValue::new(corner_radius)
                            .speed(0.5)
                            .range(0.0..=160.0),
                    );
                    ui.end_row();
                });
        }
        SourceKind::Text {
            text,
            font_size,
            color,
            drop_shadow,
            shadow_color,
            monospace,
            read_from_file,
            file_path,
        } => {
            ui.add_space(6.0);
            ui.checkbox(read_from_file, "Lire depuis un fichier (.txt)");
            if *read_from_file {
                ui.horizontal(|ui| {
                    let lbl = file_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("Aucun fichier");
                    ui.small(lbl);
                    if ui.small_button("Choisir .txt...").clicked() {
                        action = UiAction::PickTextFile(sel_id);
                    }
                });
            } else {
                ui.add(
                    egui::TextEdit::multiline(text)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text("Contenu texte..."),
                );
            }
            ui.add_space(4.0);
            ui.add(egui::Slider::new(font_size, 12.0..=180.0).text("Taille (px)"));
            ui.horizontal(|ui| {
                ui.label("Couleur");
                ui.color_edit_button_rgba_unmultiplied(color);
                ui.checkbox(monospace, "Monospace");
            });
            ui.horizontal(|ui| {
                ui.checkbox(drop_shadow, "Ombre portée");
                if *drop_shadow {
                    ui.color_edit_button_rgba_unmultiplied(shadow_color);
                }
            });
        }
        SourceKind::NestedScene { scene_id } => {
            ui.add_space(6.0);
            let curr_name = allowed_nested_scenes
                .iter()
                .find(|(id, _)| id == scene_id)
                .map_or("Scène...", |(_, n)| n.as_str());
            ui.horizontal(|ui| {
                ui.label("Scène cible");
                egui::ComboBox::from_id_salt("inspector_nested_scene_target")
                    .selected_text(curr_name)
                    .show_ui(ui, |ui| {
                        for (cand_id, cand_name) in &allowed_nested_scenes {
                            ui.selectable_value(scene_id, *cand_id, cand_name);
                        }
                    });
            });
        }
        SourceKind::MediaFile {
            looping, playing, ..
        } => {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.checkbox(playing, "Lecture");
                ui.checkbox(looping, "Boucle");
                if ui.small_button("⏮ Redémarrer").clicked() {
                    action = UiAction::RestartMedia(sel_id);
                }
            });
        }
        SourceKind::ScreenCapture { show_cursor, .. } => {
            ui.add_space(6.0);
            ui.checkbox(show_cursor, "Afficher le curseur système");
            if ui.button("Changer d'écran / fenêtre").clicked() {
                action = UiAction::RepickScreenCapture(sel_id);
            }
        }
        SourceKind::Image { .. } | SourceKind::Webcam { .. } | SourceKind::Group { .. } => {}
    }

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.checkbox(&mut item.transform.flip_x, "Miroir H");
        ui.checkbox(&mut item.transform.flip_y, "Miroir V");
    });

    ui.add_space(6.0);
    ui.collapsing("Rognage (Alt + poignée)", |ui| {
        let crop = &mut item.transform.crop;
        let max_lr = 0.95;
        ui.add(
            egui::Slider::new(&mut crop.left, 0.0..=(max_lr - crop.right).max(0.0)).text("Gauche"),
        );
        ui.add(
            egui::Slider::new(&mut crop.right, 0.0..=(max_lr - crop.left).max(0.0)).text("Droite"),
        );
        ui.add(
            egui::Slider::new(&mut crop.top, 0.0..=(max_lr - crop.bottom).max(0.0)).text("Haut"),
        );
        ui.add(egui::Slider::new(&mut crop.bottom, 0.0..=(max_lr - crop.top).max(0.0)).text("Bas"));
    });

    ui.add_space(6.0);
    ui.collapsing("Filtres GPU (Source)", |ui| {
        let act = render_filter_stack_editor(
            ui,
            &mut item.filters,
            Some(sel_id),
            shader_errors,
            "src_filters",
        );
        if !matches!(act, UiAction::None) {
            action = act;
        }
    });

    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Ajuster (Ctrl+F)")
            .on_hover_text("Ajuster proportionnellement au canevas")
            .clicked()
        {
            action = UiAction::FitSourceToCanvas(sel_id);
        }
        if ui
            .button("Centrer")
            .on_hover_text("Centrer sans changer l'échelle")
            .clicked()
        {
            action = UiAction::CenterSourceInCanvas(sel_id);
        }
        if ui.button("Réinitialiser").clicked() {
            action = UiAction::ResetSourceTransform(sel_id);
        }
    });

    ui.add_space(8.0);
    ui.collapsing("Filtres GPU (Scène entière)", |ui| {
        let act = render_filter_stack_editor(
            ui,
            &mut scene.filters,
            None,
            shader_errors,
            "scene_filters_below",
        );
        if !matches!(act, UiAction::None) {
            action = act;
        }
    });

    action
}

/// Bottom OBS-style dock adapting cleanly between Simple and Advanced modes.
#[allow(clippy::too_many_arguments)]
pub fn show_bottom_dock(
    ui: &mut egui::Ui,
    project: &mut StudioProject,
    capture_snapshot: &CaptureSnapshot,
    audio_manager: &AudioManager,
    telemetry: &SessionTelemetry,
    discovered_shaders: &[PathBuf],
    shader_errors: &HashMap<PathBuf, String>,
    selected_item_id: &mut Option<SourceId>,
    new_scene_name: &mut String,
    has_last_clip: bool,
) -> UiAction {
    let mut action = UiAction::None;

    if project.ui_mode == UiMode::Simple {
        ui.columns(4, |cols| {
            panel_frame(&mut cols[0], "Scènes", |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("simple_scenes_scroll")
                    .max_height(88.0)
                    .show(ui, |ui| {
                        let active_id = project.active_scene_id;
                        for scene in &project.scenes {
                            let is_selected = active_id == Some(scene.id);
                            if ui.selectable_label(is_selected, &scene.name).clicked() {
                                action = UiAction::SwitchScene(scene.id);
                            }
                        }
                    });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(new_scene_name)
                            .hint_text("Nouvelle scène...")
                            .desired_width(110.0),
                    );
                    if ui.button("+").on_hover_text("Ajouter une scène").clicked() {
                        let name = if new_scene_name.trim().is_empty() {
                            format!("Scène {}", project.scenes.len() + 1)
                        } else {
                            new_scene_name.trim().to_owned()
                        };
                        new_scene_name.clear();
                        action = UiAction::AddScene(name);
                    }
                });
                ui.add_space(2.0);
                render_transition_quick_picker(
                    ui,
                    &mut project.transition,
                    discovered_shaders,
                    "simple_transition_kind",
                );
            });

            panel_frame(&mut cols[1], "Filtres rapides", |ui| {
                let sel = *selected_item_id;
                let Some(item) = project
                    .active_scene_mut()
                    .and_then(|s| sel.and_then(|id| s.find_item_mut(id)))
                else {
                    ui.weak(
                        "Cliquez une source sur le canevas pour ajuster ses filtres essentiels.",
                    );
                    return;
                };
                ui.strong(&item.name);
                ui.add(egui::Slider::new(&mut item.transform.opacity, 0.0..=1.0).text("Opacité"));

                // Essential quick sliders: Rounded corners, Brightness, Green screen toggle.
                let mut radius = item
                    .filters
                    .iter()
                    .find_map(|f| match f {
                        VideoFilter::RoundedMask {
                            enabled: true,
                            border_radius,
                            ..
                        } => Some(*border_radius),
                        _ => None,
                    })
                    .unwrap_or(0.0);
                if ui
                    .add(egui::Slider::new(&mut radius, 0.0..=120.0).text("Arrondi (px)"))
                    .changed()
                {
                    if let Some(VideoFilter::RoundedMask {
                        enabled,
                        border_radius,
                        ..
                    }) = item
                        .filters
                        .iter_mut()
                        .find(|f| matches!(f, VideoFilter::RoundedMask { .. }))
                    {
                        *enabled = radius > 0.5;
                        *border_radius = radius;
                    } else if radius > 0.5 {
                        item.filters.push(VideoFilter::rounded_mask(radius));
                    }
                }

                let mut brightness = item
                    .filters
                    .iter()
                    .find_map(|f| match f {
                        VideoFilter::ColorCorrection {
                            enabled: true,
                            brightness,
                            ..
                        } => Some(*brightness),
                        _ => None,
                    })
                    .unwrap_or(0.0);
                if ui
                    .add(egui::Slider::new(&mut brightness, -0.4..=0.4).text("Luminosité"))
                    .changed()
                {
                    if let Some(VideoFilter::ColorCorrection {
                        enabled,
                        brightness: b,
                        ..
                    }) = item
                        .filters
                        .iter_mut()
                        .find(|f| matches!(f, VideoFilter::ColorCorrection { .. }))
                    {
                        *enabled = true;
                        *b = brightness;
                    } else {
                        item.filters.push(VideoFilter::ColorCorrection {
                            enabled: true,
                            brightness,
                            contrast: 1.0,
                            saturation: 1.0,
                            gamma: 1.0,
                        });
                    }
                }

                let mut chroma_on = item
                    .filters
                    .iter()
                    .any(|f| matches!(f, VideoFilter::ChromaKey { enabled: true, .. }));
                if ui
                    .checkbox(&mut chroma_on, "Fond vert (Chroma Key)")
                    .changed()
                {
                    if let Some(VideoFilter::ChromaKey { enabled, .. }) = item
                        .filters
                        .iter_mut()
                        .find(|f| matches!(f, VideoFilter::ChromaKey { .. }))
                    {
                        *enabled = chroma_on;
                    } else if chroma_on {
                        item.filters.push(VideoFilter::ChromaKey {
                            enabled: true,
                            key_color: [0.0, 0.72, 0.25],
                            similarity: 0.18,
                            smoothness: 0.08,
                            spill_reduction: 0.35,
                        });
                    }
                }
            });

            panel_frame(&mut cols[2], "Mixeur Audio (Simple)", |ui| {
                if project.audio.channels.is_empty() {
                    ui.weak("Aucune piste audio active.");
                }
                egui::ScrollArea::vertical()
                    .id_salt("simple_audio_scroll")
                    .max_height(155.0)
                    .show(ui, |ui| {
                        for channel in &mut project.audio.channels {
                            let meters = audio_manager.track_meters(channel.id);
                            ui.horizontal(|ui| {
                                ui.label(&channel.name);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let mute_text = if channel.muted {
                                            egui::RichText::new("Muet")
                                                .color(egui::Color32::from_rgb(248, 113, 113))
                                        } else {
                                            egui::RichText::new("Actif")
                                        };
                                        if ui.small_button(mute_text).clicked() {
                                            channel.muted = !channel.muted;
                                        }
                                        ui.small(format!("{:.0} dB", channel.gain_db));
                                    },
                                );
                            });
                            ui.add(
                                egui::Slider::new(&mut channel.gain_db, -60.0..=12.0)
                                    .show_value(false),
                            );
                            draw_vu_meter(ui, meters, 5.0);
                            ui.add_space(4.0);
                        }
                    });
            });

            panel_frame(&mut cols[3], "Contrôles", |ui| {
                let ctrl_act = render_controls_panel(ui, project, telemetry, has_last_clip, true);
                if !matches!(ctrl_act, UiAction::None) {
                    action = ctrl_act;
                }
            });
        });
        return action;
    }

    ui.columns(4, |cols| {
        // 1. Scènes + Transition
        panel_frame(&mut cols[0], "Scènes", |ui| {
            egui::ScrollArea::vertical()
                .id_salt("scenes_scroll")
                .max_height(86.0)
                .show(ui, |ui| {
                    let active_id = project.active_scene_id;
                    for scene in &project.scenes {
                        let is_selected = active_id == Some(scene.id);
                        if ui.selectable_label(is_selected, &scene.name).clicked() {
                            action = UiAction::SwitchScene(scene.id);
                        }
                    }
                });

            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(new_scene_name)
                        .hint_text("Nouvelle scène...")
                        .desired_width(110.0),
                );
                if ui.button("+").on_hover_text("Ajouter une scène").clicked() {
                    let name = if new_scene_name.trim().is_empty() {
                        format!("Scène {}", project.scenes.len() + 1)
                    } else {
                        new_scene_name.trim().to_owned()
                    };
                    new_scene_name.clear();
                    action = UiAction::AddScene(name);
                }
                let can_remove = project.scenes.len() > 1;
                if ui
                    .add_enabled(can_remove, egui::Button::new("-"))
                    .on_hover_text("Supprimer la scène active")
                    .clicked()
                    && let Some(active_id) = project.active_scene_id
                {
                    action = UiAction::RemoveScene(active_id);
                }
            });
            ui.add_space(2.0);
            render_transition_quick_picker(
                ui,
                &mut project.transition,
                discovered_shaders,
                "scene_transition_kind",
            );
            ui.horizontal(|ui| {
                if ui.small_button("⚡ Macros...").clicked() {
                    action = UiAction::OpenMacros;
                }
                if !shader_errors.is_empty() {
                    ui.colored_label(
                        egui::Color32::from_rgb(248, 113, 113),
                        format!("⚠ {} erreur(s) WGSL", shader_errors.len()),
                    );
                }
            });
        });

        // 2. Sources
        panel_frame(&mut cols[1], "Sources", |ui| {
            let mut nestable_scenes: Vec<(SceneId, String)> = Vec::new();
            if let Some(active_id) = project.active_scene_id {
                for candidate in &project.scenes {
                    if !project.would_create_scene_cycle(active_id, candidate.id) {
                        nestable_scenes.push((candidate.id, candidate.name.clone()));
                    }
                }
            }
            egui::ScrollArea::vertical()
                .id_salt("sources_scroll")
                .max_height(112.0)
                .show(ui, |ui| {
                    if let Some(scene) = project.active_scene_mut() {
                        let folders: Vec<(SourceId, String)> = scene
                            .items
                            .iter()
                            .filter(|it| matches!(it.kind, SourceKind::Group { .. }))
                            .map(|it| (it.id, it.name.clone()))
                            .collect();
                        let folder_ids: std::collections::HashSet<SourceId> =
                            folders.iter().map(|(id, _)| *id).collect();
                        let top_order_ids: Vec<(SourceId, bool, Option<SourceId>)> = scene
                            .items
                            .iter()
                            .rev()
                            .map(|it| {
                                (
                                    it.id,
                                    matches!(it.kind, SourceKind::Group { .. }),
                                    it.group_id,
                                )
                            })
                            .collect();

                        for (item_id, is_group, group_id) in top_order_ids {
                            if !is_group
                                && let Some(gid) = group_id
                                && folder_ids.contains(&gid)
                            {
                                // Rendered indented inside its parent folder below.
                                continue;
                            }

                            render_source_tree_row(
                                ui,
                                scene,
                                item_id,
                                false,
                                &folders,
                                capture_snapshot,
                                selected_item_id,
                                &mut action,
                            );

                            if is_group {
                                let expanded = scene
                                    .find_item(item_id)
                                    .is_some_and(|it| matches!(it.kind, SourceKind::Group { expanded: true }));
                                if expanded {
                                    let child_ids: Vec<SourceId> = scene
                                        .items
                                        .iter()
                                        .rev()
                                        .filter(|c| {
                                            !matches!(c.kind, SourceKind::Group { .. })
                                                && c.group_id == Some(item_id)
                                        })
                                        .map(|c| c.id)
                                        .collect();
                                    for child_id in child_ids {
                                        render_source_tree_row(
                                            ui,
                                            scene,
                                            child_id,
                                            true,
                                            &folders,
                                            capture_snapshot,
                                            selected_item_id,
                                            &mut action,
                                        );
                                    }
                                }
                            }
                        }

                        if scene.items.is_empty() {
                            ui.weak("Aucune source. Ajoutez un écran, une webcam ou une image.");
                        }
                    }
                });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("+ Écran / Fenêtre")
                    .on_hover_text("Ajouter une capture d'écran ou de fenêtre (Portail Wayland/X11 + PipeWire)")
                    .clicked()
                {
                    action = UiAction::AddScreenCapture;
                }
                if ui
                    .button("+ Webcam")
                    .on_hover_text("Ajouter une caméra V4L2")
                    .clicked()
                {
                    action = UiAction::OpenWebcamPicker;
                }
                if ui
                    .button("+ Image")
                    .on_hover_text("Ajouter une image PNG/JPEG/WebP")
                    .clicked()
                {
                    action = UiAction::AddImageFromDialog;
                }
                if ui
                    .button("+ Texte")
                    .on_hover_text("Ajouter un overlay Texte (ou fichier .txt surveillé)")
                    .clicked()
                {
                    action = UiAction::AddTextSource;
                }
                if ui
                    .button("+ Couleur")
                    .on_hover_text("Ajouter un bloc couleur")
                    .clicked()
                {
                    action = UiAction::AddColorSource;
                }
                if ui
                    .button("+ Cadre")
                    .on_hover_text("Ajouter une bordure / cadre webcam")
                    .clicked()
                {
                    action = UiAction::AddFrameSource;
                }
                if ui
                    .button("+ Média")
                    .on_hover_text("Ajouter une vidéo locale (.mp4, .mkv, .webm avec alpha)")
                    .clicked()
                {
                    action = UiAction::AddMediaFileFromDialog;
                }
                ui.menu_button("+ Scène", |ui| {
                    if nestable_scenes.is_empty() {
                        ui.weak("Créez une autre scène sans cycle pour l'imbriquer.");
                    } else {
                        for (sid, sname) in &nestable_scenes {
                            if ui.button(sname).clicked() {
                                action = UiAction::AddNestedScene(*sid);
                                ui.close();
                            }
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                let has_sel = selected_item_id.is_some();
                if ui
                    .add_enabled(has_sel, egui::Button::new("▲"))
                    .on_hover_text("Monter d'un plan")
                    .clicked()
                    && let Some(id) = *selected_item_id
                {
                    action = UiAction::MoveSourceForward(id);
                }
                if ui
                    .add_enabled(has_sel, egui::Button::new("▼"))
                    .on_hover_text("Descendre d'un plan")
                    .clicked()
                    && let Some(id) = *selected_item_id
                {
                    action = UiAction::MoveSourceBackward(id);
                }
                if ui
                    .add_enabled(has_sel, egui::Button::new("Supprimer"))
                    .on_hover_text("Supprimer la source sélectionnée")
                    .clicked()
                    && let Some(id) = *selected_item_id
                {
                    action = UiAction::RemoveSource(id);
                }
                if ui
                    .button("+ 📁 Dossier")
                    .on_hover_text("Créer un dossier / groupe de sources")
                    .clicked()
                {
                    action = UiAction::CreateGroupFromSelected;
                }
            });
        });

        // 3. Mixeur Audio (DSP temps réel lock-free + vu-mètres Peak/RMS)
        panel_frame(&mut cols[2], "Mixeur Audio", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .small_button("+ Piste")
                    .on_hover_text("Ajouter un micro, une sortie système ou une application")
                    .clicked()
                {
                    action = UiAction::OpenAudioPicker;
                }
                if ui
                    .small_button("↻")
                    .on_hover_text("Reconnecter les pistes audio en attente")
                    .clicked()
                {
                    action = UiAction::RetryFailedAudioTracks;
                }
                let master = audio_manager.master_meters();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.small(format!(
                        "Master {:.0} dB",
                        linear_to_db(master.peak_left.max(master.peak_right))
                    ));
                });
            });
            draw_vu_meter(ui, audio_manager.master_meters(), 4.0);
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .id_salt("audio_mixer_scroll")
                .max_height(135.0)
                .show(ui, |ui| {
                    let other_channels: Vec<(AudioChannelId, String)> = project
                        .audio
                        .channels
                        .iter()
                        .map(|c| (c.id, c.name.clone()))
                        .collect();
                    let mut remove_id: Option<AudioChannelId> = None;
                    for channel in &mut project.audio.channels {
                        let meters = audio_manager.track_meters(channel.id);
                        ui.horizontal(|ui| {
                            let badge = match channel.source_kind {
                                AudioSourceKind::DesktopMonitor
                                | AudioSourceKind::OutputMonitorNode { .. } => "🔊",
                                AudioSourceKind::Microphone { .. } => "🎙",
                                AudioSourceKind::Application { .. } => "📱",
                                AudioSourceKind::MediaSource { .. } => "🎬",
                            };
                            ui.label(format!("{badge} {}", channel.name));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button("×")
                                        .on_hover_text("Supprimer la piste")
                                        .clicked()
                                    {
                                        remove_id = Some(channel.id);
                                    }
                                    let mute_text = if channel.muted {
                                        egui::RichText::new("Muet")
                                            .color(egui::Color32::from_rgb(248, 113, 113))
                                    } else {
                                        egui::RichText::new("Actif")
                                    };
                                    if ui.small_button(mute_text).clicked() {
                                        channel.muted = !channel.muted;
                                    }
                                    let gate_text = if channel.noise_gate_enabled {
                                        egui::RichText::new("Gate")
                                            .color(egui::Color32::from_rgb(56, 189, 248))
                                    } else {
                                        egui::RichText::new("Gate")
                                            .color(egui::Color32::from_gray(130))
                                    };
                                    if ui
                                        .small_button(gate_text)
                                        .on_hover_text("Activer / Désactiver le Noise Gate")
                                        .clicked()
                                    {
                                        channel.noise_gate_enabled = !channel.noise_gate_enabled;
                                    }
                                    let rnn_text = if channel.rnnoise_enabled {
                                        egui::RichText::new("RNN")
                                            .color(egui::Color32::from_rgb(52, 211, 153))
                                    } else {
                                        egui::RichText::new("RNN")
                                            .color(egui::Color32::from_gray(130))
                                    };
                                    if ui
                                        .small_button(rnn_text)
                                        .on_hover_text("Suppression de bruit neuronale RNNoise (nnnoiseless)")
                                        .clicked()
                                    {
                                        channel.rnnoise_enabled = !channel.rnnoise_enabled;
                                    }
                                    ui.small(format!("{:.1} dB", channel.gain_db));
                                },
                            );
                        });
                        ui.add(
                            egui::Slider::new(&mut channel.gain_db, -60.0..=12.0)
                                .show_value(false),
                        );
                        draw_vu_meter(ui, meters, 6.0);
                        egui::CollapsingHeader::new(
                            egui::RichText::new("DSP (Gate / Compresseur / Ducking)").small(),
                        )
                        .id_salt(("dsp_adv", channel.id))
                        .show(ui, |ui| {
                                if channel.noise_gate_enabled {
                                    ui.add(
                                        egui::Slider::new(
                                            &mut channel.noise_gate_threshold_db,
                                            -60.0..=-10.0,
                                        )
                                        .text("Seuil Gate")
                                        .suffix(" dB"),
                                    );
                                }
                                ui.checkbox(&mut channel.compressor_enabled, "Compresseur dynamique");
                                if channel.compressor_enabled {
                                    ui.add(
                                        egui::Slider::new(
                                            &mut channel.compressor_threshold_db,
                                            -50.0..=0.0,
                                        )
                                        .text("Seuil")
                                        .suffix(" dB"),
                                    );
                                    ui.add(
                                        egui::Slider::new(&mut channel.compressor_ratio, 1.0..=16.0)
                                            .text("Ratio"),
                                    );
                                    ui.horizontal(|ui| {
                                        ui.small("Attaque");
                                        ui.add(
                                            egui::DragValue::new(&mut channel.compressor_attack_ms)
                                                .speed(0.5)
                                                .range(0.5..=200.0)
                                                .suffix(" ms"),
                                        );
                                        ui.small("Relâche");
                                        ui.add(
                                            egui::DragValue::new(&mut channel.compressor_release_ms)
                                                .speed(2.0)
                                                .range(10.0..=1000.0)
                                                .suffix(" ms"),
                                        );
                                    });
                                }
                                ui.checkbox(&mut channel.ducking_enabled, "Sidechain Ducking");
                                if channel.ducking_enabled {
                                    let current_lbl = match channel.ducking_source_id {
                                        None => "Auto (Tous les micros)".to_owned(),
                                        Some(src_id) => other_channels
                                            .iter()
                                            .find(|(id, _)| *id == src_id)
                                            .map_or_else(
                                                || "Piste inconnue".to_owned(),
                                                |(_, n)| n.clone(),
                                            ),
                                    };
                                    egui::ComboBox::from_id_salt(("duck_src", channel.id))
                                        .selected_text(current_lbl)
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut channel.ducking_source_id,
                                                None,
                                                "Auto (Tous les micros)",
                                            );
                                            for (cand_id, cand_name) in &other_channels {
                                                if *cand_id != channel.id {
                                                    ui.selectable_value(
                                                        &mut channel.ducking_source_id,
                                                        Some(*cand_id),
                                                        cand_name,
                                                    );
                                                }
                                            }
                                        });
                                    ui.add(
                                        egui::Slider::new(
                                            &mut channel.ducking_threshold_db,
                                            -55.0..=-5.0,
                                        )
                                        .text("Seuil voix")
                                        .suffix(" dB"),
                                    );
                                    ui.add(
                                        egui::Slider::new(
                                            &mut channel.ducking_amount_db,
                                            -30.0..=0.0,
                                        )
                                        .text("Atténuation")
                                        .suffix(" dB"),
                                    );
                                }
                            });
                        ui.add_space(4.0);
                    }
                    if let Some(id) = remove_id {
                        action = UiAction::RemoveAudioTrack(id);
                    }
                });
        });

        // 4. Contrôles
        panel_frame(&mut cols[3], "Contrôles", |ui| {
            let ctrl_act = render_controls_panel(ui, project, telemetry, has_last_clip, false);
            if !matches!(ctrl_act, UiAction::None) {
                action = ctrl_act;
            }
        });
    });

    action
}

#[allow(clippy::too_many_arguments)]
fn render_source_tree_row(
    ui: &mut egui::Ui,
    scene: &mut vexs_core::Scene,
    item_id: SourceId,
    indented: bool,
    folders: &[(SourceId, String)],
    capture_snapshot: &CaptureSnapshot,
    selected_item_id: &mut Option<SourceId>,
    action: &mut UiAction,
) {
    let Some(item) = scene.find_item_mut(item_id) else {
        return;
    };
    let is_sel = *selected_item_id == Some(item.id);
    ui.horizontal(|ui| {
        if indented {
            ui.add_space(16.0);
        }
        if let SourceKind::Group { expanded } = &mut item.kind {
            let arrow = if *expanded { "▾ 📂" } else { "▸ 📁" };
            if ui
                .small_button(arrow)
                .on_hover_text("Plier / Déplier le dossier")
                .clicked()
            {
                *expanded = !*expanded;
            }
        }
        let vis_label = if item.visible { "👁" } else { "—" };
        if ui
            .small_button(vis_label)
            .on_hover_text("Afficher / Masquer")
            .clicked()
        {
            item.visible = !item.visible;
        }
        let lock_label = if item.locked { "🔒" } else { "🔓" };
        if ui
            .small_button(lock_label)
            .on_hover_text("Verrouiller / Déverrouiller")
            .clicked()
        {
            item.locked = !item.locked;
        }
        let is_group = matches!(item.kind, SourceKind::Group { .. });
        if !is_group && let Some(cap_state) = capture_snapshot.state_for(item.id) {
            let (badge, color) = capture_badge(&cap_state);
            ui.colored_label(color, badge)
                .on_hover_text(format_capture_state(&cap_state).0);
        }
        let row_resp = ui.selectable_label(is_sel, &item.name);
        if row_resp.clicked() {
            *selected_item_id = Some(item.id);
        }
        let current_group = item.group_id;
        row_resp.context_menu(|ui| {
            if is_group {
                if ui.button("Dissocier le dossier").clicked() {
                    *action = UiAction::UngroupFolder(item_id);
                    ui.close();
                }
            } else {
                if ui.button("Ajuster à l'écran (Ctrl+F)").clicked() {
                    *action = UiAction::FitSourceToCanvas(item_id);
                    ui.close();
                }
                if ui.button("Centrer sur le canevas").clicked() {
                    *action = UiAction::CenterSourceInCanvas(item_id);
                    ui.close();
                }
                ui.menu_button("Dossier / Groupe", |ui| {
                    if current_group.is_some() && ui.button("Sortir du dossier").clicked() {
                        *action = UiAction::AssignToGroup(item_id, None);
                        ui.close();
                    }
                    for (fid, fname) in folders {
                        let checked = current_group == Some(*fid);
                        if ui.selectable_label(checked, fname).clicked() {
                            *action = UiAction::AssignToGroup(item_id, Some(*fid));
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Créer un nouveau dossier").clicked() {
                        *selected_item_id = Some(item_id);
                        *action = UiAction::CreateGroupFromSelected;
                        ui.close();
                    }
                });
                ui.separator();
                if ui.button("Réinitialiser").clicked() {
                    *action = UiAction::ResetSourceTransform(item_id);
                    ui.close();
                }
            }
            if ui.button("Supprimer").clicked() {
                *action = UiAction::RemoveSource(item_id);
                ui.close();
            }
        });
        if !is_group
            && let Some(stats) = capture_snapshot.stats_for(item.id)
            && stats.measured_fps > 0.0
        {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(format!("{:.1} fps", stats.measured_fps));
            });
        }
    });
}

fn render_controls_panel(
    ui: &mut egui::Ui,
    project: &StudioProject,
    telemetry: &SessionTelemetry,
    has_last_clip: bool,
    simple_mode: bool,
) -> UiAction {
    let mut action = UiAction::None;
    let is_recording = telemetry.record_active;
    let is_streaming = telemetry.stream_active;
    let is_replay = telemetry.replay_active;

    ui.vertical_centered_justified(|ui| {
        let stream_btn = if is_streaming {
            egui::Button::new(
                egui::RichText::new("⏹ Arrêter le Stream")
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(egui::Color32::from_rgb(126, 34, 206))
        } else {
            egui::Button::new("📡 Démarrer le Stream")
        };
        if ui.add(stream_btn).clicked() {
            action = UiAction::ToggleStream;
        }

        let rec_btn = if is_recording {
            egui::Button::new(
                egui::RichText::new("⏹ Arrêter l'enregistrement")
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(egui::Color32::from_rgb(200, 45, 45))
        } else {
            egui::Button::new("⏺ Démarrer l'enregistrement")
        };
        if ui.add(rec_btn).clicked() {
            action = UiAction::ToggleRecording;
        }

        let replay_btn = if is_replay {
            egui::Button::new(
                egui::RichText::new("⏹ Arrêter le Replay Buffer")
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(egui::Color32::from_rgb(14, 116, 144))
        } else {
            egui::Button::new("⟲ Démarrer le Replay Buffer")
        };
        if ui.add(replay_btn).clicked() {
            action = UiAction::ToggleReplayBuffer;
        }

        if ui
            .add_enabled(is_replay, egui::Button::new("💾 Sauvegarder le Replay"))
            .on_hover_text(format!(
                "Sauvegarde instantanée sur disque ({})",
                project.replay.save_hotkey
            ))
            .clicked()
        {
            action = UiAction::SaveReplay;
        }

        ui.horizontal(|ui| {
            let chapter_txt = if telemetry.chapter_count > 0 && is_recording {
                format!("🚩 Chapitre ({})", telemetry.chapter_count)
            } else {
                "🚩 Ajouter un chapitre".to_owned()
            };
            if ui
                .add_enabled(is_recording, egui::Button::new(chapter_txt))
                .on_hover_text(
                    "Insérer un marqueur de chapitre horodaté dans le .mkv / .mp4 (Ctrl+M)",
                )
                .clicked()
            {
                action = UiAction::AddChapterMarker;
            }
            if ui
                .add_enabled(has_last_clip, egui::Button::new("✂ Découper le clip"))
                .on_hover_text("Ouvrir la découpe rapide sans ré-encodage du dernier clip / replay")
                .clicked()
            {
                action = UiAction::OpenTrimLastClip;
            }
        });
    });

    if !simple_mode {
        ui.separator();
        ui.horizontal(|ui| {
            if ui.small_button("⚙ Paramètres").clicked() {
                action = UiAction::OpenSettings;
            }
            if ui.small_button("Dossier...").clicked() {
                action = UiAction::ChooseRecordingDir;
            }
            if ui.small_button("Sauver").clicked() {
                action = UiAction::SaveProjectDialog;
            }
            if ui.small_button("Ouvrir").clicked() {
                action = UiAction::LoadProjectDialog;
            }
        });
    }

    action
}

fn panel_frame(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_min_height(195.0);
            ui.strong(title);
            ui.separator();
            add_contents(ui);
        });
}

/// Helper creating a [`SceneItem`] for a selected image path with centered default placement.
pub fn build_image_item(path: PathBuf, canvas: &StudioProject) -> SceneItem {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Image")
        .to_owned();
    let mut item = SceneItem::new(name, SourceKind::Image { path });
    item.transform = Transform2D {
        position: [
            (canvas.canvas.width as f32) * 0.1,
            (canvas.canvas.height as f32) * 0.1,
        ],
        ..Transform2D::default()
    };
    item
}

fn format_capture_state(state: &CaptureState) -> (String, egui::Color32) {
    match state {
        CaptureState::Starting => (
            "Démarrage...".to_owned(),
            egui::Color32::from_rgb(250, 204, 21),
        ),
        CaptureState::Active => ("Actif".to_owned(), egui::Color32::from_rgb(74, 222, 128)),
        CaptureState::Paused => ("En pause".to_owned(), egui::Color32::from_rgb(251, 146, 60)),
        CaptureState::Stopped => ("Arrêté".to_owned(), egui::Color32::from_gray(150)),
        CaptureState::Error(msg) => (
            format!("Erreur : {msg}"),
            egui::Color32::from_rgb(248, 113, 113),
        ),
    }
}

fn capture_badge(state: &CaptureState) -> (&'static str, egui::Color32) {
    match state {
        CaptureState::Starting => ("⏳", egui::Color32::from_rgb(250, 204, 21)),
        CaptureState::Active => ("●", egui::Color32::from_rgb(74, 222, 128)),
        CaptureState::Paused => ("⏸", egui::Color32::from_rgb(251, 146, 60)),
        CaptureState::Stopped => ("○", egui::Color32::from_gray(150)),
        CaptureState::Error(_) => ("!", egui::Color32::from_rgb(248, 113, 113)),
    }
}

/// Modal dialog listing detected V4L2 webcams and capture presets.
pub fn show_webcam_picker_modal(ctx: &egui::Context, picker: &mut WebcamPickerState) -> UiAction {
    if !picker.open {
        return UiAction::None;
    }

    let mut action = UiAction::None;
    let mut keep_open = picker.open;

    egui::Window::new("Ajouter une webcam")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            if let Some(err) = &picker.error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }

            if picker.devices.is_empty() {
                ui.label("Aucune webcam V4L2 détectée sur le système.");
            } else {
                ui.label("Périphérique vidéo :");
                for (idx, dev) in picker.devices.iter().enumerate() {
                    let label = format!("#{} — {}", dev.index, dev.name);
                    ui.radio_value(&mut picker.selected_index, idx, label)
                        .on_hover_text(&dev.description);
                }

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Résolution :");
                    let current_label = WebcamPickerState::PRESETS
                        .get(picker.resolution_preset)
                        .map_or("1280×720 (HD)", |(_, _, lbl)| *lbl);
                    egui::ComboBox::from_id_salt("webcam_res_combo")
                        .selected_text(current_label)
                        .show_ui(ui, |ui| {
                            for (idx, (_, _, lbl)) in WebcamPickerState::PRESETS.iter().enumerate()
                            {
                                ui.selectable_value(&mut picker.resolution_preset, idx, *lbl);
                            }
                        });
                });

                ui.horizontal(|ui| {
                    ui.label("Cadence :");
                    ui.radio_value(&mut picker.fps, 30, "30 fps");
                    ui.radio_value(&mut picker.fps, 60, "60 fps");
                });
            }

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Rafraîchir").clicked() {
                    action = UiAction::RefreshWebcams;
                }
                let can_add = picker.devices.get(picker.selected_index).is_some();
                if ui
                    .add_enabled(can_add, egui::Button::new("Ajouter à la scène"))
                    .clicked()
                    && let Some(device) = picker.devices.get(picker.selected_index).cloned()
                {
                    let (w, h, _) = WebcamPickerState::PRESETS
                        .get(picker.resolution_preset)
                        .copied()
                        .unwrap_or((1280, 720, ""));
                    let fps = if picker.fps == 0 { 30 } else { picker.fps };
                    action = UiAction::AddWebcam {
                        device,
                        width: w,
                        height: h,
                        fps,
                    };
                    picker.open = false;
                }
            });
        });

    if !keep_open {
        picker.open = false;
    }

    action
}

/// Draws a stereo Peak + RMS vu-meter scaled over `[-60, 0] dBFS`.
fn draw_vu_meter(ui: &mut egui::Ui, meters: MeterSnapshot, height: f32) {
    let desired_size = egui::vec2(ui.available_width(), height * 2.0 + 2.0);
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, egui::Color32::from_gray(22));

    let db_to_norm = |lin: f32| -> f32 { ((linear_to_db(lin) + 60.0) / 60.0).clamp(0.0, 1.0) };

    let lanes = [
        (
            egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), height)),
            db_to_norm(meters.rms_left),
            db_to_norm(meters.peak_left),
        ),
        (
            egui::Rect::from_min_size(
                egui::pos2(rect.left(), rect.top() + height + 2.0),
                egui::vec2(rect.width(), height),
            ),
            db_to_norm(meters.rms_right),
            db_to_norm(meters.peak_right),
        ),
    ];

    for (lane_rect, rms_norm, peak_norm) in lanes {
        let rms_w = lane_rect.width() * rms_norm;
        if rms_w > 0.5 {
            let color = if peak_norm > 0.92 {
                egui::Color32::from_rgb(239, 68, 68)
            } else if peak_norm > 0.78 {
                egui::Color32::from_rgb(250, 204, 21)
            } else {
                egui::Color32::from_rgb(34, 197, 94)
            };
            let fill_rect =
                egui::Rect::from_min_size(lane_rect.min, egui::vec2(rms_w, lane_rect.height()));
            painter.rect_filled(fill_rect, 1.5, color);
        }

        if peak_norm > 0.01 {
            let tick_x = lane_rect.left() + lane_rect.width() * peak_norm;
            let tick_rect = egui::Rect::from_min_size(
                egui::pos2((tick_x - 1.0).max(lane_rect.left()), lane_rect.top()),
                egui::vec2(2.0, lane_rect.height()),
            );
            painter.rect_filled(tick_rect, 0.5, egui::Color32::from_gray(235));
        }
    }
}

/// Modal dialog listing PipeWire microphones, system monitors, and active application streams.
pub fn show_audio_picker_modal(ctx: &egui::Context, picker: &mut AudioPickerState) -> UiAction {
    if !picker.open {
        return UiAction::None;
    }

    let mut action = UiAction::None;
    let mut keep_open = picker.open;

    egui::Window::new("Ajouter une piste audio (PipeWire)")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_width(380.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            if let Some(err) = &picker.error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }

            ui.horizontal(|ui| {
                if ui.button("Audio Bureau (défaut)").clicked() {
                    action = UiAction::AddAudioSource {
                        name: "Audio Bureau".to_owned(),
                        kind: AudioSourceKind::DesktopMonitor,
                    };
                    picker.open = false;
                }
                if ui.button("Microphone (défaut)").clicked() {
                    action = UiAction::AddAudioSource {
                        name: "Microphone".to_owned(),
                        kind: AudioSourceKind::Microphone { device_node: None },
                    };
                    picker.open = false;
                }
                if ui.button("Rafraîchir").clicked() {
                    action = UiAction::RefreshAudioSources;
                }
            });

            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("audio_picker_devices")
                .max_height(220.0)
                .show(ui, |ui| {
                    for dev in &picker.devices {
                        let (tag, kind) = match dev.kind {
                            AudioDeviceKind::Input => (
                                "[Micro]",
                                AudioSourceKind::Microphone {
                                    device_node: Some(dev.node_name.clone()),
                                },
                            ),
                            AudioDeviceKind::OutputMonitor => (
                                "[Sortie]",
                                AudioSourceKind::OutputMonitorNode {
                                    device_node: dev.node_name.clone(),
                                },
                            ),
                            AudioDeviceKind::Application => (
                                "[App]",
                                AudioSourceKind::Application {
                                    target_app: dev.description.clone(),
                                },
                            ),
                        };
                        ui.horizontal(|ui| {
                            ui.label(format!("{tag} {}", dev.description));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Ajouter").clicked() {
                                        action = UiAction::AddAudioSource {
                                            name: dev.description.clone(),
                                            kind,
                                        };
                                        picker.open = false;
                                    }
                                },
                            );
                        });
                    }
                    if picker.devices.is_empty() {
                        ui.weak("Aucun périphérique ou flux détecté pour le moment.");
                    }
                });

            ui.separator();
            ui.horizontal(|ui| {
                ui.label("App ciblée :");
                ui.add(
                    egui::TextEdit::singleline(&mut picker.custom_app_name)
                        .hint_text("ex: Firefox, OBS, Discord...")
                        .desired_width(170.0),
                );
                let can_add = !picker.custom_app_name.trim().is_empty();
                if ui
                    .add_enabled(can_add, egui::Button::new("Ajouter App"))
                    .clicked()
                {
                    let app = picker.custom_app_name.trim().to_owned();
                    picker.custom_app_name.clear();
                    action = UiAction::AddAudioSource {
                        name: app.clone(),
                        kind: AudioSourceKind::Application { target_app: app },
                    };
                    picker.open = false;
                }
            });
        });

    if !keep_open {
        picker.open = false;
    }

    action
}

/// Settings dialog covering Transitions, Replay Buffer, Streaming (RTMP/RTMPS/SRT), and Recording.
#[allow(clippy::too_many_arguments)]
pub fn show_settings_modal(
    ctx: &egui::Context,
    project: &mut StudioProject,
    settings: &mut SettingsModalState,
    discovered_shaders: &[PathBuf],
    shader_errors: &HashMap<PathBuf, String>,
    hotkey_status: &HotkeyStatus,
    outputs_active: bool,
) -> UiAction {
    if !settings.open {
        return UiAction::None;
    }

    let mut action = UiAction::None;
    let mut keep_open = settings.open;

    egui::Window::new("Paramètres VEXS")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_width(510.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("settings_modal_scroll")
                .max_height(560.0)
                .show(ui, |ui| {
                    ui.heading("Transition GPU & Shaders WGSL");
                    let tr_act = render_advanced_transition_editor(
                        ui,
                        &mut project.transition,
                        discovered_shaders,
                        shader_errors,
                    );
                    if !matches!(tr_act, UiAction::None) {
                        action = tr_act;
                    }
                    ui.separator();
                    ui.heading("Presets intelligents");
                    ui.add_enabled_ui(!outputs_active, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            for preset in EncodingPreset::ALL {
                                if ui.button(preset.display_name()).clicked() {
                                    action = UiAction::ApplyEncodingPreset(preset);
                                }
                            }
                        });
                    });
                    ui.small(format!(
                        "Profil actif : {}×{} @ {}/{} fps • Stream {} kbps • Enreg. {} kbps (.{})",
                        project.canvas.width,
                        project.canvas.height,
                        project.canvas.fps_num,
                        project.canvas.fps_den,
                        project.streaming.video_bitrate_kbps,
                        project.recording.video_bitrate_kbps,
                        project.recording.container.extension(),
                    ));
                    ui.separator();
                    ui.heading("Streaming en direct (RTMP / RTMPS / SRT)");
                    ui.add_enabled_ui(!outputs_active, |ui| {
                        egui::Grid::new("settings_stream_grid")
                            .num_columns(2)
                            .spacing([10.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Protocole");
                                egui::ComboBox::from_id_salt("settings_stream_proto")
                                    .selected_text(project.streaming.protocol.display_name())
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut project.streaming.protocol,
                                            StreamProtocol::Rtmp,
                                            StreamProtocol::Rtmp.display_name(),
                                        );
                                        ui.selectable_value(
                                            &mut project.streaming.protocol,
                                            StreamProtocol::Rtmps,
                                            StreamProtocol::Rtmps.display_name(),
                                        );
                                        ui.selectable_value(
                                            &mut project.streaming.protocol,
                                            StreamProtocol::Srt,
                                            StreamProtocol::Srt.display_name(),
                                        );
                                    });
                                ui.end_row();

                                ui.label("URL serveur");
                                ui.add(
                                    egui::TextEdit::singleline(&mut project.streaming.server_url)
                                        .desired_width(290.0)
                                        .hint_text("rtmp://live.twitch.tv/app ou srt://host:9000"),
                                );
                                ui.end_row();

                                ui.label("Clé de stream");
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(
                                            &mut project.streaming.stream_key,
                                        )
                                        .password(!settings.reveal_stream_key)
                                        .desired_width(235.0)
                                        .hint_text("Clé secrète / streamid"),
                                    );
                                    let eye = if settings.reveal_stream_key {
                                        "Masquer"
                                    } else {
                                        "Afficher"
                                    };
                                    if ui.small_button(eye).clicked() {
                                        settings.reveal_stream_key = !settings.reveal_stream_key;
                                    }
                                });
                                ui.end_row();

                                ui.label("Débit vidéo (kbps)");
                                ui.add(
                                    egui::DragValue::new(&mut project.streaming.video_bitrate_kbps)
                                        .speed(100.0)
                                        .range(500..=50_000),
                                );
                                ui.end_row();

                                ui.label("Débit audio AAC (kbps)");
                                ui.add(
                                    egui::DragValue::new(&mut project.streaming.audio_bitrate_kbps)
                                        .speed(16.0)
                                        .range(64..=320),
                                );
                                ui.end_row();
                            });
                    });

                    ui.separator();
                    ui.heading("Tampon de relecture (Replay Buffer RAM)");
                    ui.horizontal(|ui| {
                        ui.label("Fenêtre glissante :");
                        ui.add(
                            egui::Slider::new(
                                &mut project.replay.duration_secs,
                                MIN_REPLAY_DURATION_SECS..=MAX_REPLAY_DURATION_SECS,
                            )
                            .suffix(" s"),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label("Raccourci sauvegarde :");
                        ui.add(
                            egui::TextEdit::singleline(&mut settings.hotkey_draft)
                                .desired_width(140.0),
                        );
                        if ui.button("Appliquer").clicked() {
                            action = UiAction::ApplyReplayHotkey(settings.hotkey_draft.clone());
                        }
                    });
                    match hotkey_status {
                        HotkeyStatus::GlobalActive(s) => {
                            ui.colored_label(
                                egui::Color32::from_rgb(74, 222, 128),
                                format!("Raccourci global système actif : {s}"),
                            );
                        }
                        HotkeyStatus::LocalFallback { shortcut, reason } => {
                            ui.colored_label(
                                egui::Color32::from_rgb(250, 204, 21),
                                format!("Mode fenêtre ({shortcut}) — {reason}"),
                            );
                        }
                    }

                    ui.separator();
                    ui.heading("Enregistrement & Encodeur");
                    ui.add_enabled_ui(!outputs_active, |ui| {
                        egui::Grid::new("settings_rec_grid")
                            .num_columns(2)
                            .spacing([10.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Dossier de sortie");
                                ui.horizontal(|ui| {
                                    ui.small(project.recording.output_dir.display().to_string());
                                    if ui.small_button("Parcourir...").clicked() {
                                        action = UiAction::ChooseRecordingDir;
                                    }
                                });
                                ui.end_row();

                                ui.label("Conteneur");
                                egui::ComboBox::from_id_salt("settings_rec_container")
                                    .selected_text(format!(
                                        ".{}",
                                        project.recording.container.extension()
                                    ))
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut project.recording.container,
                                            RecordingContainer::Mkv,
                                            ".mkv (recommandé)",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.container,
                                            RecordingContainer::Mp4,
                                            ".mp4",
                                        );
                                    });
                                ui.end_row();

                                ui.label("Encodeur GPU / Vidéo");
                                let enc_lbl = match project.recording.encoder_preference {
                                    VideoEncoderPreference::Auto => "Auto (GPU puis x264)",
                                    VideoEncoderPreference::Nvenc => "NVIDIA NVENC (H.264)",
                                    VideoEncoderPreference::HevcNvenc => "NVIDIA NVENC (HEVC)",
                                    VideoEncoderPreference::MediaFoundation => {
                                        "Windows Media Foundation (h264_mf)"
                                    }
                                    VideoEncoderPreference::Vaapi => "Linux VA-API",
                                    VideoEncoderPreference::SoftwareX264 => "Logiciel libx264",
                                };
                                egui::ComboBox::from_id_salt("settings_rec_encoder")
                                    .selected_text(enc_lbl)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::Auto,
                                            "Auto (GPU puis x264)",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::Nvenc,
                                            "NVIDIA NVENC (H.264)",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::HevcNvenc,
                                            "NVIDIA NVENC (HEVC)",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::MediaFoundation,
                                            "Windows Media Foundation (h264_mf)",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::Vaapi,
                                            "Linux VA-API",
                                        );
                                        ui.selectable_value(
                                            &mut project.recording.encoder_preference,
                                            VideoEncoderPreference::SoftwareX264,
                                            "Logiciel libx264",
                                        );
                                    });
                                ui.end_row();

                                ui.label("Débit enregistrement");
                                ui.add(
                                    egui::DragValue::new(&mut project.recording.video_bitrate_kbps)
                                        .speed(200.0)
                                        .range(1000..=100_000)
                                        .suffix(" kbps"),
                                );
                                ui.end_row();
                            });
                        ui.checkbox(
                            &mut project.recording.multitrack_audio,
                            "Enregistrement audio multipiste (mix + pistes séparées)",
                        );
                    });
                    if outputs_active {
                        ui.small(
                    "Arrêtez le stream / enregistrement pour modifier l'encodeur ou les débits.",
                );
                    }
                });
        });

    if !keep_open {
        settings.open = false;
    }

    action
}

/// Lightweight modal for instant lossless clip trimming (`Début (In)` / `Fin (Out)`).
pub fn show_trim_modal(ctx: &egui::Context, trim: &mut TrimModalState) -> UiAction {
    if !trim.open {
        return UiAction::None;
    }

    let mut action = UiAction::None;
    let mut keep_open = trim.open;
    egui::Window::new("Découper le clip (Remux instantané)")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(430.0)
        .show(ctx, |ui| {
            let Some(src_path) = trim.source_path.clone() else {
                ui.weak("Aucun clip récent disponible.");
                return;
            };
            let fname = src_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("clip");
            ui.strong(format!("Fichier : {fname}"));
            let max_dur = trim.duration_secs.max(0.2);
            ui.small(format!("Durée totale détectée : {max_dur:.2} s"));
            ui.separator();

            ui.add(
                egui::Slider::new(&mut trim.start_secs, 0.0..=(max_dur - 0.1).max(0.1))
                    .text("Début (In)")
                    .suffix(" s"),
            );
            if trim.end_secs <= trim.start_secs + 0.05 {
                trim.end_secs = (trim.start_secs + 0.1).min(max_dur);
            }
            ui.add(
                egui::Slider::new(
                    &mut trim.end_secs,
                    (trim.start_secs + 0.1).min(max_dur)..=max_dur,
                )
                .text("Fin (Out)")
                .suffix(" s"),
            );

            let segment = (trim.end_secs - trim.start_secs).max(0.0);
            ui.label(format!(
                "Segment exporté : {segment:.2} s (copie directe sans ré-encodage)"
            ));

            if let Some((msg, is_err)) = &trim.status {
                let col = if *is_err {
                    egui::Color32::from_rgb(248, 113, 113)
                } else {
                    egui::Color32::from_rgb(52, 211, 153)
                };
                ui.colored_label(col, msg);
            }

            ui.separator();
            ui.horizontal(|ui| {
                let valid = segment > 0.05;
                if ui
                    .add_enabled(valid, egui::Button::new("✂ Exporter la découpe"))
                    .clicked()
                {
                    action = UiAction::ExecuteTrim {
                        src: src_path,
                        start_secs: trim.start_secs,
                        end_secs: trim.end_secs,
                    };
                }
                if ui.button("Fermer").clicked() {
                    trim.open = false;
                }
            });
        });

    if !keep_open {
        trim.open = false;
    }

    action
}

/// Modal "À propos" displaying the embedded VEXS logo, version, license, and repository link.
pub fn show_about_modal(ctx: &egui::Context, open: &mut bool, logo_tex: &egui::TextureHandle) {
    if !*open {
        return;
    }

    let mut keep_open = *open;
    egui::Window::new("À propos de VEXS")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(380.0)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(6.0);
                ui.add(
                    egui::Image::new(egui::load::SizedTexture::new(
                        logo_tex.id(),
                        egui::vec2(96.0, 96.0),
                    ))
                    .corner_radius(12.0),
                );
                ui.add_space(8.0);
                ui.heading(
                    egui::RichText::new("VEXS").color(egui::Color32::from_rgb(52, 211, 153)),
                );
                ui.strong("Video Engine & eXchange Studio");
                ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
                ui.add_space(4.0);
                ui.small("Suite de capture, composition GPU et streaming temps réel 100 % Rust.");
                ui.add_space(8.0);
                ui.label("Licence : MIT / Apache-2.0");
                ui.horizontal(|ui| {
                    ui.label("Dépôt :");
                    ui.hyperlink_to(
                        "github.com/Endiox28/VEXS",
                        "https://github.com/Endiox28/VEXS",
                    );
                });
                ui.add_space(10.0);
                if ui.button("Fermer").clicked() {
                    *open = false;
                }
            });
        });

    if !keep_open {
        *open = false;
    }
}

/// Bottom-most telemetry status bar displaying compositor FPS, frame budget alert, upload bitrate, Replay RAM, WebSocket, and encoder.
pub fn show_status_bar(
    ui: &mut egui::Ui,
    compositor_tel: &CompositorTelemetry,
    telemetry: &SessionTelemetry,
    hotkey_status: &HotkeyStatus,
    ws_status: &str,
) {
    ui.horizontal_wrapped(|ui| {
        let over_budget = compositor_tel.frame_budget_ms > 0.0
            && compositor_tel.frame_time_ms > compositor_tel.frame_budget_ms;
        let fps_tip = format!(
            "Horloge GPU découplée : {:.2} ms / budget {:.2} ms (slots readback en vol : {})",
            compositor_tel.frame_time_ms,
            compositor_tel.frame_budget_ms,
            compositor_tel.in_flight_readback_slots
        );
        if over_budget {
            ui.colored_label(
                egui::Color32::from_rgb(248, 113, 113),
                format!(
                    "⚠ Compositeur : {:.1} fps • {:.1}/{:.1} ms",
                    compositor_tel.measured_fps,
                    compositor_tel.frame_time_ms,
                    compositor_tel.frame_budget_ms
                ),
            )
            .on_hover_text(fps_tip);
        } else {
            ui.colored_label(
                egui::Color32::from_rgb(52, 211, 153),
                format!(
                    "Compositeur : {:.1} fps • {:.1} ms",
                    compositor_tel.measured_fps, compositor_tel.frame_time_ms
                ),
            )
            .on_hover_text(fps_tip);
        }
        ui.separator();

        let enc_text = telemetry
            .active_encoder
            .map_or("Encodeur : Prêt", |enc| enc.display_label());
        ui.small(format!(
            "Encodeur : {enc_text} ({:.1} fps)",
            telemetry.encoded_fps
        ));
        ui.separator();

        if telemetry.record_active {
            let secs = telemetry.record_elapsed.as_secs();
            ui.colored_label(
                egui::Color32::from_rgb(248, 113, 113),
                format!("REC {:02}:{:02}", secs / 60, secs % 60),
            );
        } else {
            ui.small("REC : Inactif");
        }
        ui.separator();

        if telemetry.stream_active {
            let secs = telemetry.stream_elapsed.as_secs();
            ui.colored_label(
                egui::Color32::from_rgb(192, 132, 252),
                format!(
                    "LIVE {:02}:{:02} • {} kbps",
                    secs / 60,
                    secs % 60,
                    telemetry.stream_kbps
                ),
            );
        } else {
            ui.small("LIVE : Hors ligne");
        }
        ui.separator();

        if telemetry.replay_active {
            let ram_mb = (telemetry.replay_ram_bytes as f64) / (1024.0 * 1024.0);
            ui.colored_label(
                egui::Color32::from_rgb(56, 189, 248),
                format!(
                    "Replay : {:.1} Mo ({:.0} s)",
                    ram_mb, telemetry.replay_cached_secs
                ),
            );
        } else {
            ui.small("Replay : Inactif");
        }
        ui.separator();

        let total_drops = compositor_tel
            .compositor_dropped_frames
            .saturating_add(telemetry.dropped_frames);
        let drop_tip = format!(
            "Compositeur : {} | Readback : {} | Encodeur : {}",
            compositor_tel.compositor_dropped_frames,
            compositor_tel.readback_drops,
            telemetry.dropped_frames
        );
        if total_drops > 0 {
            ui.colored_label(
                egui::Color32::from_rgb(251, 191, 36),
                format!("Pertes : {total_drops}"),
            )
            .on_hover_text(drop_tip);
        } else {
            ui.small("Pertes : 0").on_hover_text(drop_tip);
        }
        ui.separator();

        ui.small(ws_status)
            .on_hover_text("Serveur WebSocket de contrôle distant (JSON)");
        ui.separator();

        let (hk_label, hk_tip) = match hotkey_status {
            HotkeyStatus::GlobalActive(s) => (
                format!("Raccourci : {s} (Global)"),
                "Raccourci global système actif",
            ),
            HotkeyStatus::LocalFallback { shortcut, reason } => {
                (format!("Raccourci : {shortcut} (Fenêtre)"), reason.as_str())
            }
        };
        ui.small(hk_label).on_hover_text(hk_tip);
    });
}
