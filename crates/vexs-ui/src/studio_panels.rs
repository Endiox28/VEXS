//! Progressive UI editors for GPU Transitions, ordered Video Filter Stacks, and Scene Macros.

use std::collections::HashMap;
use std::path::PathBuf;

use eframe::egui;
use vexs_core::{
    MacroAction, MacroId, MacroSequence, MacroTrigger, SlideDirection, SourceId, StudioProject,
    TransitionConfig, TransitionEasing, TransitionKind, VideoFilter,
};

use crate::panels::UiAction;

/// State for the Studio Macros & Automations modal window.
#[derive(Debug, Default)]
pub struct MacrosModalState {
    pub open: bool,
    pub selected_id: Option<MacroId>,
    pub new_macro_name: String,
}

/// Draws a quick 1-click transition preset selector and duration box (usable in Simple & Advanced modes).
pub fn render_transition_quick_picker(
    ui: &mut egui::Ui,
    transition: &mut TransitionConfig,
    discovered_shaders: &[PathBuf],
    id_salt: &str,
) {
    ui.horizontal(|ui| {
        ui.small("Transition :");
        let tr_lbl = transition_short_label(&transition.kind);
        egui::ComboBox::from_id_salt(id_salt)
            .width(102.0)
            .selected_text(tr_lbl)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::Cut),
                        "Cut (Coupure)",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::Cut;
                }
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::Crossfade),
                        "Fade (Fondu)",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::Crossfade;
                }
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::Slide { .. }),
                        "Slide (Glissement)",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::Slide {
                        direction: SlideDirection::Left,
                    };
                }
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::Wipe { .. }),
                        "Wipe (Volet)",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::Wipe {
                        angle_deg: 0.0,
                        softness: 0.08,
                    };
                }
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::ZoomRotate),
                        "ZoomRotate",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::ZoomRotate;
                }
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::LumaMatte { .. }),
                        "LumaMatte",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::LumaMatte {
                        mask_path: None,
                        softness: 0.08,
                    };
                }
                let default_custom = discovered_shaders.first().cloned();
                if ui
                    .selectable_label(
                        matches!(transition.kind, TransitionKind::CustomShader { .. }),
                        "Shader .wgsl",
                    )
                    .clicked()
                {
                    transition.kind = TransitionKind::CustomShader {
                        shader_path: default_custom,
                    };
                }
            });

        if !matches!(transition.kind, TransitionKind::Cut) {
            ui.add(
                egui::DragValue::new(&mut transition.duration_ms)
                    .speed(10.0)
                    .range(50..=5000)
                    .suffix(" ms"),
            );
        }
    });
}

fn transition_short_label(kind: &TransitionKind) -> &'static str {
    match kind {
        TransitionKind::Cut => "Cut",
        TransitionKind::Crossfade => "Fade",
        TransitionKind::Slide { .. } => "Slide",
        TransitionKind::Wipe { .. } => "Wipe",
        TransitionKind::ZoomRotate => "ZoomRotate",
        TransitionKind::LumaMatte { .. } => "LumaMatte",
        TransitionKind::CustomShader { .. } => ".wgsl",
    }
}

/// Renders fine-grained parameters for GPU transitions (directions, curves, custom WGSL & luma mattes).
pub fn render_advanced_transition_editor(
    ui: &mut egui::Ui,
    transition: &mut TransitionConfig,
    discovered_shaders: &[PathBuf],
    shader_errors: &HashMap<PathBuf, String>,
) -> UiAction {
    let mut action = UiAction::None;

    render_transition_quick_picker(ui, transition, discovered_shaders, "adv_transition_kind");

    match &mut transition.kind {
        TransitionKind::Slide { direction } => {
            ui.horizontal(|ui| {
                ui.label("Direction :");
                for (dir, lbl) in [
                    (SlideDirection::Left, "◀ Gauche"),
                    (SlideDirection::Right, "▶ Droite"),
                    (SlideDirection::Up, "▲ Haut"),
                    (SlideDirection::Down, "▼ Bas"),
                ] {
                    ui.selectable_value(direction, dir, lbl);
                }
            });
        }
        TransitionKind::Wipe {
            angle_deg,
            softness,
        } => {
            ui.add(egui::Slider::new(angle_deg, 0.0..=360.0).text("Angle (°)"));
            ui.add(egui::Slider::new(softness, 0.005..=0.5).text("Douceur bord"));
        }
        TransitionKind::ZoomRotate => {
            ui.add(egui::Slider::new(&mut transition.intensity, 0.1..=4.0).text("Intensité zoom"));
            ui.add(
                egui::Slider::new(&mut transition.angle_deg, -360.0..=360.0).text("Rotation (°)"),
            );
        }
        TransitionKind::LumaMatte {
            mask_path,
            softness,
        } => {
            ui.add(egui::Slider::new(softness, 0.005..=0.5).text("Douceur luma"));
            let mask_name = mask_path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("Dégradé radial intégré");
            ui.horizontal(|ui| {
                ui.label(format!("Masque : {mask_name}"));
                if ui.small_button("Image...").clicked() {
                    action = UiAction::PickLumaMatteMask;
                }
                if mask_path.is_some() && ui.small_button("Défaut").clicked() {
                    action = UiAction::ClearLumaMatteMask;
                }
            });
            if let Some(p) = mask_path
                && let Some(err) = shader_errors.get(p)
            {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
        }
        TransitionKind::CustomShader { shader_path } => {
            ui.horizontal(|ui| {
                ui.label("Fichier .wgsl :");
                let current_name = shader_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("Aucun shader");
                egui::ComboBox::from_id_salt("custom_tr_shader_combo")
                    .selected_text(current_name)
                    .show_ui(ui, |ui| {
                        for candidate in discovered_shaders {
                            let lbl = candidate
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("shader.wgsl");
                            if ui
                                .selectable_label(shader_path.as_ref() == Some(candidate), lbl)
                                .clicked()
                            {
                                *shader_path = Some(candidate.clone());
                            }
                        }
                    });
                if ui.small_button("Importer...").clicked() {
                    action = UiAction::PickTransitionShader;
                }
                if ui
                    .small_button("↻")
                    .on_hover_text("Actualiser la liste")
                    .clicked()
                {
                    action = UiAction::RefreshTransitionShaders;
                }
                if ui
                    .small_button("📂")
                    .on_hover_text("Ouvrir ~/.config/vexs/transitions/")
                    .clicked()
                {
                    action = UiAction::OpenTransitionsFolder;
                }
            });
            ui.add(egui::Slider::new(&mut transition.intensity, 0.0..=4.0).text("Intensité"));
            ui.add(egui::Slider::new(&mut transition.angle_deg, -360.0..=360.0).text("Angle (°)"));
            ui.horizontal(|ui| {
                ui.label("Couleur shader :");
                ui.color_edit_button_rgba_unmultiplied(&mut transition.color);
            });
            if let Some(p) = shader_path
                && let Some(err) = shader_errors.get(p)
            {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(69, 18, 24))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(220, 38, 38)))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(254, 202, 202),
                            format!("Repli sur Fade — Erreur WGSL : {err}"),
                        );
                    });
            }
        }
        TransitionKind::Cut | TransitionKind::Crossfade => {}
    }

    if !matches!(transition.kind, TransitionKind::Cut) {
        ui.horizontal(|ui| {
            ui.label("Courbe :");
            let easing_lbl = match transition.easing {
                TransitionEasing::Linear => "Linéaire",
                TransitionEasing::EaseInOut => "EaseInOut",
                TransitionEasing::CubicBezier { .. } => "CubicBezier",
            };
            egui::ComboBox::from_id_salt("tr_easing_combo")
                .selected_text(easing_lbl)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            matches!(transition.easing, TransitionEasing::Linear),
                            "Linéaire",
                        )
                        .clicked()
                    {
                        transition.easing = TransitionEasing::Linear;
                    }
                    if ui
                        .selectable_label(
                            matches!(transition.easing, TransitionEasing::EaseInOut),
                            "EaseInOut",
                        )
                        .clicked()
                    {
                        transition.easing = TransitionEasing::EaseInOut;
                    }
                    if ui
                        .selectable_label(
                            matches!(transition.easing, TransitionEasing::CubicBezier { .. }),
                            "CubicBezier",
                        )
                        .clicked()
                    {
                        transition.easing = TransitionEasing::CubicBezier {
                            x1: 0.25,
                            y1: 0.1,
                            x2: 0.25,
                            y2: 1.0,
                        };
                    }
                });
            if ui.small_button("▶ Tester").clicked() {
                action = UiAction::TestTransition;
            }
        });
        if let TransitionEasing::CubicBezier { x1, y1, x2, y2 } = &mut transition.easing {
            ui.horizontal(|ui| {
                ui.small("P1");
                ui.add(
                    egui::DragValue::new(x1)
                        .speed(0.02)
                        .range(0.0..=1.0)
                        .prefix("x:"),
                );
                ui.add(
                    egui::DragValue::new(y1)
                        .speed(0.02)
                        .range(-0.5..=1.5)
                        .prefix("y:"),
                );
                ui.small("P2");
                ui.add(
                    egui::DragValue::new(x2)
                        .speed(0.02)
                        .range(0.0..=1.0)
                        .prefix("x:"),
                );
                ui.add(
                    egui::DragValue::new(y2)
                        .speed(0.02)
                        .range(-0.5..=1.5)
                        .prefix("y:"),
                );
            });
        }
    }

    action
}

/// Renders an ordered, reorderable GPU video filter stack for a source (`item_id = Some`) or scene (`None`).
pub fn render_filter_stack_editor(
    ui: &mut egui::Ui,
    filters: &mut Vec<VideoFilter>,
    owner_item_id: Option<SourceId>,
    shader_errors: &HashMap<PathBuf, String>,
    id_prefix: &str,
) -> UiAction {
    let mut action = UiAction::None;

    ui.horizontal_wrapped(|ui| {
        if ui.small_button("+ Chroma Key").clicked() {
            filters.push(VideoFilter::ChromaKey {
                enabled: true,
                key_color: [0.0, 0.72, 0.25],
                similarity: 0.18,
                smoothness: 0.08,
                spill_reduction: 0.35,
            });
        }
        if ui.small_button("+ Colorimétrie").clicked() {
            filters.push(VideoFilter::ColorCorrection {
                enabled: true,
                brightness: 0.0,
                contrast: 1.0,
                saturation: 1.0,
                gamma: 1.0,
            });
        }
        if ui.small_button("+ Coins / Bordure").clicked() {
            filters.push(VideoFilter::rounded_mask(24.0));
        }
        if ui.small_button("+ Shader .wgsl").clicked() {
            let new_idx = filters.len();
            filters.push(VideoFilter::CustomShader {
                enabled: true,
                shader_path: None,
                intensity: 1.0,
                angle_deg: 0.0,
                color: [0.2, 0.85, 0.65, 1.0],
            });
            action = UiAction::PickCustomFilterShader {
                item_id: owner_item_id,
                filter_idx: new_idx,
            };
        }
    });

    let mut remove_idx: Option<usize> = None;
    let mut swap_pair: Option<(usize, usize)> = None;
    let total = filters.len();

    for (idx, filter) in filters.iter_mut().enumerate() {
        ui.push_id((id_prefix, idx), |ui| {
            ui.separator();
            let title = filter.display_name();
            let enabled_ref = match filter {
                VideoFilter::ChromaKey { enabled, .. }
                | VideoFilter::ColorCorrection { enabled, .. }
                | VideoFilter::RoundedMask { enabled, .. }
                | VideoFilter::CustomShader { enabled, .. } => enabled,
            };

            ui.horizontal(|ui| {
                ui.checkbox(enabled_ref, title);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("×")
                        .on_hover_text("Supprimer ce filtre")
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                    if idx + 1 < total && ui.small_button("▼").clicked() {
                        swap_pair = Some((idx, idx + 1));
                    }
                    if idx > 0 && ui.small_button("▲").clicked() {
                        swap_pair = Some((idx - 1, idx));
                    }
                });
            });

            match filter {
                VideoFilter::ChromaKey {
                    key_color,
                    similarity,
                    smoothness,
                    spill_reduction,
                    ..
                } => {
                    ui.horizontal(|ui| {
                        ui.label("Clé RGB");
                        ui.color_edit_button_rgb(key_color);
                        if ui.small_button("Vert").clicked() {
                            *key_color = [0.0, 0.72, 0.25];
                        }
                        if ui.small_button("Bleu").clicked() {
                            *key_color = [0.08, 0.30, 0.85];
                        }
                    });
                    ui.add(egui::Slider::new(similarity, 0.01..=0.80).text("Similarité"));
                    ui.add(egui::Slider::new(smoothness, 0.001..=0.40).text("Douceur"));
                    ui.add(egui::Slider::new(spill_reduction, 0.0..=1.0).text("Anti-reflet"));
                }
                VideoFilter::ColorCorrection {
                    brightness,
                    contrast,
                    saturation,
                    gamma,
                    ..
                } => {
                    ui.add(egui::Slider::new(brightness, -0.5..=0.5).text("Luminosité"));
                    ui.add(egui::Slider::new(contrast, 0.2..=2.5).text("Contraste"));
                    ui.add(egui::Slider::new(saturation, 0.0..=2.5).text("Saturation"));
                    ui.add(egui::Slider::new(gamma, 0.3..=2.5).text("Gamma"));
                }
                VideoFilter::RoundedMask {
                    border_radius,
                    border_thickness,
                    border_color,
                    shadow_offset,
                    shadow_blur,
                    shadow_color,
                    ..
                } => {
                    ui.add(egui::Slider::new(border_radius, 0.0..=240.0).text("Rayon (px)"));
                    ui.add(egui::Slider::new(border_thickness, 0.0..=32.0).text("Bordure (px)"));
                    if *border_thickness > 0.0 {
                        ui.horizontal(|ui| {
                            ui.label("Couleur bordure :");
                            ui.color_edit_button_rgba_unmultiplied(border_color);
                        });
                    }
                    ui.add(egui::Slider::new(shadow_blur, 0.0..=64.0).text("Ombre portée (px)"));
                    if *shadow_blur > 0.0 {
                        ui.horizontal(|ui| {
                            ui.label("Décalage :");
                            ui.add(
                                egui::DragValue::new(&mut shadow_offset[0])
                                    .speed(0.5)
                                    .prefix("X:"),
                            );
                            ui.add(
                                egui::DragValue::new(&mut shadow_offset[1])
                                    .speed(0.5)
                                    .prefix("Y:"),
                            );
                            ui.color_edit_button_rgba_unmultiplied(shadow_color);
                        });
                    }
                }
                VideoFilter::CustomShader {
                    shader_path,
                    intensity,
                    angle_deg,
                    color,
                    ..
                } => {
                    let fname = shader_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("Aucun .wgsl sélectionné");
                    ui.horizontal(|ui| {
                        ui.small(fname);
                        if ui.small_button("Importer .wgsl...").clicked() {
                            action = UiAction::PickCustomFilterShader {
                                item_id: owner_item_id,
                                filter_idx: idx,
                            };
                        }
                    });
                    ui.add(egui::Slider::new(intensity, 0.0..=4.0).text("Intensité"));
                    ui.add(egui::Slider::new(angle_deg, -360.0..=360.0).text("Angle (°)"));
                    ui.horizontal(|ui| {
                        ui.label("Couleur :");
                        ui.color_edit_button_rgba_unmultiplied(color);
                    });
                    if let Some(path) = shader_path
                        && let Some(err) = shader_errors.get(path)
                    {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgb(69, 18, 24))
                            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(220, 38, 38)))
                            .corner_radius(4.0)
                            .inner_margin(egui::Margin::same(5))
                            .show(ui, |ui| {
                                ui.colored_label(
                                    egui::Color32::from_rgb(254, 202, 202),
                                    format!("Erreur WGSL : {err}"),
                                );
                            });
                    }
                }
            }
        });
    }

    if let Some((a, b)) = swap_pair {
        filters.swap(a, b);
    }
    if let Some(idx) = remove_idx {
        filters.remove(idx);
    }

    action
}

/// Visual editor window for scene triggers, keyboard shortcuts, and asynchronous action macros.
pub fn show_macros_modal(
    ctx: &egui::Context,
    project: &mut StudioProject,
    modal: &mut MacrosModalState,
) -> UiAction {
    if !modal.open {
        return UiAction::None;
    }

    let mut action = UiAction::None;
    let mut keep_open = modal.open;

    let scenes_lookup: Vec<(vexs_core::SceneId, String)> = project
        .scenes
        .iter()
        .map(|s| (s.id, s.name.clone()))
        .collect();
    let all_sources: Vec<(vexs_core::SceneId, SourceId, String)> = project
        .scenes
        .iter()
        .flat_map(|s| {
            s.items
                .iter()
                .map(|i| (s.id, i.id, format!("{} / {}", s.name, i.name)))
        })
        .collect();

    egui::Window::new("Macros & Automatisations de Scènes")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_size([720.0, 440.0])
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            ui.columns(2, |cols| {
                // Left column: macro list
                cols[0].strong("Séquences configurées");
                cols[0].separator();
                egui::ScrollArea::vertical()
                    .id_salt("macros_list_scroll")
                    .max_height(290.0)
                    .show(&mut cols[0], |ui| {
                        for m in &project.macros {
                            let selected = modal.selected_id == Some(m.id);
                            let prefix = if m.enabled { "⚡" } else { "○" };
                            if ui
                                .selectable_label(selected, format!("{prefix} {}", m.name))
                                .clicked()
                            {
                                modal.selected_id = Some(m.id);
                            }
                        }
                        if project.macros.is_empty() {
                            ui.weak("Aucune macro. Créez une séquence ci-dessous.");
                        }
                    });
                cols[0].add_space(6.0);
                cols[0].horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut modal.new_macro_name)
                            .hint_text("Nom de la macro...")
                            .desired_width(140.0),
                    );
                    if ui.button("+ Ajouter").clicked() {
                        let name = if modal.new_macro_name.trim().is_empty() {
                            format!("Macro {}", project.macros.len() + 1)
                        } else {
                            modal.new_macro_name.trim().to_owned()
                        };
                        modal.new_macro_name.clear();
                        let created = MacroSequence::new(name);
                        modal.selected_id = Some(created.id);
                        project.macros.push(created);
                    }
                    if let Some(sel) = modal.selected_id
                        && ui.button("Supprimer").clicked()
                    {
                        project.macros.retain(|m| m.id != sel);
                        modal.selected_id = project.macros.first().map(|m| m.id);
                    }
                });

                // Right column: selected macro editor
                let Some(sel_id) = modal.selected_id else {
                    cols[1].weak("Sélectionnez ou ajoutez une macro à gauche.");
                    return;
                };
                let Some(macro_seq) = project.macros.iter_mut().find(|m| m.id == sel_id) else {
                    cols[1].weak("Macro introuvable.");
                    return;
                };

                cols[1].horizontal(|ui| {
                    ui.checkbox(&mut macro_seq.enabled, "Active");
                    ui.text_edit_singleline(&mut macro_seq.name);
                    if ui.button("▶ Tester").clicked() {
                        action = UiAction::RunMacro(sel_id);
                    }
                });
                cols[1].separator();

                cols[1].horizontal(|ui| {
                    ui.label("Déclencheur :");
                    let trig_lbl = match &macro_seq.trigger {
                        MacroTrigger::ManualHotkey { .. } => "Raccourci clavier",
                        MacroTrigger::OnSceneEnter { .. } => "Entrée de scène",
                        MacroTrigger::OnSceneLeave { .. } => "Sortie de scène",
                    };
                    egui::ComboBox::from_id_salt("macro_trigger_kind")
                        .selected_text(trig_lbl)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    matches!(macro_seq.trigger, MacroTrigger::ManualHotkey { .. }),
                                    "Raccourci clavier",
                                )
                                .clicked()
                            {
                                macro_seq.trigger = MacroTrigger::ManualHotkey {
                                    shortcut: "F6".to_owned(),
                                };
                            }
                            if let Some((first_id, _)) = scenes_lookup.first() {
                                if ui
                                    .selectable_label(
                                        matches!(
                                            macro_seq.trigger,
                                            MacroTrigger::OnSceneEnter { .. }
                                        ),
                                        "Entrée de scène",
                                    )
                                    .clicked()
                                {
                                    macro_seq.trigger = MacroTrigger::OnSceneEnter {
                                        scene_id: *first_id,
                                    };
                                }
                                if ui
                                    .selectable_label(
                                        matches!(
                                            macro_seq.trigger,
                                            MacroTrigger::OnSceneLeave { .. }
                                        ),
                                        "Sortie de scène",
                                    )
                                    .clicked()
                                {
                                    macro_seq.trigger = MacroTrigger::OnSceneLeave {
                                        scene_id: *first_id,
                                    };
                                }
                            }
                        });
                });

                match &mut macro_seq.trigger {
                    MacroTrigger::ManualHotkey { shortcut } => {
                        cols[1].horizontal(|ui| {
                            ui.label("Touche :");
                            ui.add(
                                egui::TextEdit::singleline(shortcut)
                                    .hint_text("ex: F6, Ctrl+1, Alt+R")
                                    .desired_width(130.0),
                            );
                        });
                    }
                    MacroTrigger::OnSceneEnter { scene_id }
                    | MacroTrigger::OnSceneLeave { scene_id } => {
                        let s_name = scenes_lookup
                            .iter()
                            .find(|(id, _)| id == scene_id)
                            .map_or("Scène...", |(_, n)| n.as_str());
                        cols[1].horizontal(|ui| {
                            ui.label("Scène cible :");
                            egui::ComboBox::from_id_salt("macro_trigger_scene")
                                .selected_text(s_name)
                                .show_ui(ui, |ui| {
                                    for (sid, name) in &scenes_lookup {
                                        ui.selectable_value(scene_id, *sid, name);
                                    }
                                });
                        });
                    }
                }

                cols[1].separator();
                cols[1].strong("Actions séquentielles :");
                cols[1].horizontal_wrapped(|ui| {
                    if ui.small_button("+ Changer scène").clicked()
                        && let Some((sid, _)) = scenes_lookup.first()
                    {
                        macro_seq
                            .actions
                            .push(MacroAction::SwitchScene { scene_id: *sid });
                    }
                    if ui.small_button("+ Visibilité source").clicked()
                        && let Some((sc_id, src_id, _)) = all_sources.first()
                    {
                        macro_seq.actions.push(MacroAction::SetSourceVisibility {
                            scene_id: *sc_id,
                            source_id: *src_id,
                            visible: true,
                        });
                    }
                    if ui.small_button("+ Paramètre filtre").clicked()
                        && let Some((sc_id, src_id, _)) = all_sources.first()
                    {
                        macro_seq.actions.push(MacroAction::SetFilterParam {
                            scene_id: *sc_id,
                            source_id: *src_id,
                            filter_index: 0,
                            enabled: Some(true),
                            intensity: None,
                        });
                    }
                    if ui.small_button("+ Pause (ms)").clicked() {
                        macro_seq
                            .actions
                            .push(MacroAction::DelayMs { duration_ms: 500 });
                    }
                    if ui.small_button("+ Sauver Replay").clicked() {
                        macro_seq.actions.push(MacroAction::TriggerReplaySave);
                    }
                });

                let mut del_step: Option<usize> = None;
                let mut swap_step: Option<(usize, usize)> = None;
                let step_len = macro_seq.actions.len();
                egui::ScrollArea::vertical()
                    .id_salt("macro_steps_scroll")
                    .max_height(210.0)
                    .show(&mut cols[1], |ui| {
                        for (idx, step) in macro_seq.actions.iter_mut().enumerate() {
                            ui.push_id(idx, |ui| {
                                ui.horizontal(|ui| {
                                    ui.small(format!("{}.", idx + 1));
                                    match step {
                                        MacroAction::SwitchScene { scene_id } => {
                                            let lbl = scenes_lookup
                                                .iter()
                                                .find(|(id, _)| id == scene_id)
                                                .map_or("Scène...", |(_, n)| n.as_str());
                                            ui.label("Scène →");
                                            egui::ComboBox::from_id_salt("step_scene")
                                                .selected_text(lbl)
                                                .show_ui(ui, |ui| {
                                                    for (sid, n) in &scenes_lookup {
                                                        ui.selectable_value(scene_id, *sid, n);
                                                    }
                                                });
                                        }
                                        MacroAction::SetSourceVisibility {
                                            scene_id,
                                            source_id,
                                            visible,
                                        } => {
                                            let lbl = all_sources
                                                .iter()
                                                .find(|(sc, id, _)| {
                                                    sc == scene_id && id == source_id
                                                })
                                                .map_or("Source...", |(_, _, n)| n.as_str());
                                            egui::ComboBox::from_id_salt("step_vis_src")
                                                .selected_text(lbl)
                                                .show_ui(ui, |ui| {
                                                    for (sc, sid, n) in &all_sources {
                                                        if ui
                                                            .selectable_label(
                                                                scene_id == sc && source_id == sid,
                                                                n,
                                                            )
                                                            .clicked()
                                                        {
                                                            *scene_id = *sc;
                                                            *source_id = *sid;
                                                        }
                                                    }
                                                });
                                            ui.checkbox(visible, "Visible");
                                        }
                                        MacroAction::SetFilterParam {
                                            scene_id,
                                            source_id,
                                            filter_index,
                                            enabled,
                                            intensity,
                                        } => {
                                            let lbl = all_sources
                                                .iter()
                                                .find(|(sc, id, _)| {
                                                    sc == scene_id && id == source_id
                                                })
                                                .map_or("Source...", |(_, _, n)| n.as_str());
                                            egui::ComboBox::from_id_salt("step_flt_src")
                                                .selected_text(lbl)
                                                .show_ui(ui, |ui| {
                                                    for (sc, sid, n) in &all_sources {
                                                        if ui
                                                            .selectable_label(
                                                                scene_id == sc && source_id == sid,
                                                                n,
                                                            )
                                                            .clicked()
                                                        {
                                                            *scene_id = *sc;
                                                            *source_id = *sid;
                                                        }
                                                    }
                                                });
                                            ui.add(
                                                egui::DragValue::new(filter_index)
                                                    .prefix("#")
                                                    .range(0..=32),
                                            );
                                            let mut en = enabled.unwrap_or(true);
                                            if ui.checkbox(&mut en, "Actif").changed() {
                                                *enabled = Some(en);
                                            }
                                            let mut has_int = intensity.is_some();
                                            if ui.checkbox(&mut has_int, "Val:").changed() {
                                                *intensity = if has_int { Some(1.0) } else { None };
                                            }
                                            if let Some(v) = intensity {
                                                ui.add(
                                                    egui::DragValue::new(v)
                                                        .speed(0.05)
                                                        .range(-2.0..=4.0),
                                                );
                                            }
                                        }
                                        MacroAction::DelayMs { duration_ms } => {
                                            ui.label("Attendre");
                                            ui.add(
                                                egui::DragValue::new(duration_ms)
                                                    .speed(50.0)
                                                    .range(10..=60_000)
                                                    .suffix(" ms"),
                                            );
                                        }
                                        MacroAction::TriggerReplaySave => {
                                            ui.label("💾 Sauvegarder le Replay Buffer");
                                        }
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("×").clicked() {
                                                del_step = Some(idx);
                                            }
                                            if idx + 1 < step_len && ui.small_button("▼").clicked()
                                            {
                                                swap_step = Some((idx, idx + 1));
                                            }
                                            if idx > 0 && ui.small_button("▲").clicked() {
                                                swap_step = Some((idx - 1, idx));
                                            }
                                        },
                                    );
                                });
                            });
                        }
                    });
                if let Some((a, b)) = swap_step {
                    macro_seq.actions.swap(a, b);
                }
                if let Some(i) = del_step {
                    macro_seq.actions.remove(i);
                }
            });
        });

    modal.open = keep_open;
    action
}
