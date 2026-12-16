//! Central canvas preview with interactive selection, move, snapping, direct crop, and 8-handle resize.

use std::collections::HashMap;

use eframe::egui;
use vexs_core::{
    CanvasConfig, CanvasRect, CropRect, Scene, SceneId, SourceId, SourceKind, StudioProject,
};

use crate::render_worker::SourceSizeLookup;

/// Size of interactive resize handles in screen points.
const HANDLE_SIZE: f32 = 10.0;
/// Hit-test radius around a resize handle in screen points.
const HANDLE_HIT_RADIUS: f32 = 8.0;
/// Minimum width/height in canvas pixels when resizing interactively.
const MIN_ITEM_CANVAS_SIZE: f32 = 16.0;
/// Magnetic snap threshold in canvas pixels near canvas edges and center axes.
const SNAP_THRESHOLD_PX: f32 = 10.0;

/// Actions triggered from the canvas preview right-click context menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasAction {
    None,
    FitToCanvas(SourceId),
    CenterInCanvas(SourceId),
    ResetTransform(SourceId),
    MoveForward(SourceId),
    MoveBackward(SourceId),
    Remove(SourceId),
}

/// Active mouse drag interaction on the canvas preview.
#[derive(Debug, Clone, Copy)]
pub enum CanvasDragState {
    /// Moving the selected item from its initial canvas position.
    Move {
        item_id: SourceId,
        start_pointer_canvas: [f32; 2],
        initial_position: [f32; 2],
    },
    /// Moving all children inside a selected folder group together.
    MoveGroup {
        group_id: SourceId,
        last_pointer_canvas: [f32; 2],
    },
    /// Resizing or direct-cropping (`Alt`) the selected item via one of its eight handles.
    Resize {
        item_id: SourceId,
        handle: ResizeHandle,
        start_pointer_canvas: [f32; 2],
        initial_rect: CanvasRect,
        initial_crop: CropRect,
        natural_size: [f32; 2],
    },
}

/// The eight resize handles around a selected source bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeHandle {
    TopLeft,
    Top,
    TopRight,
    Right,
    BottomRight,
    Bottom,
    BottomLeft,
    Left,
}

impl ResizeHandle {
    const ALL: [Self; 8] = [
        Self::TopLeft,
        Self::Top,
        Self::TopRight,
        Self::Right,
        Self::BottomRight,
        Self::Bottom,
        Self::BottomLeft,
        Self::Left,
    ];

    fn anchor_on_rect(self, rect: egui::Rect) -> egui::Pos2 {
        match self {
            Self::TopLeft => rect.left_top(),
            Self::Top => egui::pos2(rect.center().x, rect.top()),
            Self::TopRight => rect.right_top(),
            Self::Right => egui::pos2(rect.right(), rect.center().y),
            Self::BottomRight => rect.right_bottom(),
            Self::Bottom => egui::pos2(rect.center().x, rect.bottom()),
            Self::BottomLeft => rect.left_bottom(),
            Self::Left => egui::pos2(rect.left(), rect.center().y),
        }
    }

    fn cursor_icon(self) -> egui::CursorIcon {
        match self {
            Self::TopLeft | Self::BottomRight => egui::CursorIcon::ResizeNwSe,
            Self::TopRight | Self::BottomLeft => egui::CursorIcon::ResizeNeSw,
            Self::Top | Self::Bottom => egui::CursorIcon::ResizeVertical,
            Self::Left | Self::Right => egui::CursorIcon::ResizeHorizontal,
        }
    }

    const fn affects_left(self) -> bool {
        matches!(self, Self::TopLeft | Self::Left | Self::BottomLeft)
    }

    const fn affects_right(self) -> bool {
        matches!(self, Self::TopRight | Self::Right | Self::BottomRight)
    }

    const fn affects_top(self) -> bool {
        matches!(self, Self::TopLeft | Self::Top | Self::TopRight)
    }

    const fn affects_bottom(self) -> bool {
        matches!(self, Self::BottomLeft | Self::Bottom | Self::BottomRight)
    }
}

#[derive(Debug, Clone, Copy)]
struct SnapGuide {
    axis_pos_canvas: f32,
    is_center: bool,
}

/// Computes the largest aspect-ratio-preserving destination rectangle inside `available`.
fn fit_canvas_rect(available: egui::Rect, canvas: &CanvasConfig) -> egui::Rect {
    let pad = 16.0;
    let inner = available.shrink(pad);
    if inner.width() <= 1.0 || inner.height() <= 1.0 {
        return available;
    }

    let aspect = canvas.aspect_ratio().max(0.01);
    let avail_aspect = inner.width() / inner.height();
    let (w, h) = if avail_aspect > aspect {
        (inner.height() * aspect, inner.height())
    } else {
        (inner.width(), inner.width() / aspect)
    };
    egui::Rect::from_center_size(inner.center(), egui::vec2(w, h))
}

fn screen_to_canvas(pos: egui::Pos2, screen_rect: egui::Rect, canvas: &CanvasConfig) -> [f32; 2] {
    let nx = (pos.x - screen_rect.left()) / screen_rect.width().max(1.0);
    let ny = (pos.y - screen_rect.top()) / screen_rect.height().max(1.0);
    [nx * canvas.width as f32, ny * canvas.height as f32]
}

fn canvas_rect_to_screen(
    rect: CanvasRect,
    screen_rect: egui::Rect,
    canvas: &CanvasConfig,
) -> egui::Rect {
    let sx = screen_rect.width() / canvas.width.max(1) as f32;
    let sy = screen_rect.height() / canvas.height.max(1) as f32;
    egui::Rect::from_min_size(
        egui::pos2(
            screen_rect.left() + rect.x * sx,
            screen_rect.top() + rect.y * sy,
        ),
        egui::vec2(rect.width * sx, rect.height * sy),
    )
}

fn snap_axis_1d(pos: f32, extent: f32, canvas_span: f32) -> (f32, Option<SnapGuide>) {
    let targets = [
        (0.0, false),
        (canvas_span * 0.5, true),
        (canvas_span, false),
    ];
    let points = [pos, pos + extent * 0.5, pos + extent];

    let mut best_delta = SNAP_THRESHOLD_PX + 1.0;
    let mut best_guide = None;

    for (target, is_center) in targets {
        for pt in points {
            let delta = target - pt;
            if delta.abs() <= SNAP_THRESHOLD_PX && delta.abs() < best_delta.abs() {
                best_delta = delta;
                best_guide = Some(SnapGuide {
                    axis_pos_canvas: target,
                    is_center,
                });
            }
        }
    }

    if let Some(guide) = best_guide {
        (pos + best_delta, Some(guide))
    } else {
        (pos, None)
    }
}

fn apply_resize(
    handle: ResizeHandle,
    initial: CanvasRect,
    dx: f32,
    dy: f32,
    preserve_aspect: bool,
) -> CanvasRect {
    let mut left = initial.x;
    let mut top = initial.y;
    let mut right = initial.right();
    let mut bottom = initial.bottom();

    if handle.affects_left() {
        left += dx;
    }
    if handle.affects_right() {
        right += dx;
    }
    if handle.affects_top() {
        top += dy;
    }
    if handle.affects_bottom() {
        bottom += dy;
    }

    if right - left < MIN_ITEM_CANVAS_SIZE {
        if handle.affects_left() {
            left = right - MIN_ITEM_CANVAS_SIZE;
        } else {
            right = left + MIN_ITEM_CANVAS_SIZE;
        }
    }
    if bottom - top < MIN_ITEM_CANVAS_SIZE {
        if handle.affects_top() {
            top = bottom - MIN_ITEM_CANVAS_SIZE;
        } else {
            bottom = top + MIN_ITEM_CANVAS_SIZE;
        }
    }

    let mut width = right - left;
    let mut height = bottom - top;

    if preserve_aspect
        && matches!(
            handle,
            ResizeHandle::TopLeft
                | ResizeHandle::TopRight
                | ResizeHandle::BottomRight
                | ResizeHandle::BottomLeft
        )
    {
        let aspect = (initial.width / initial.height.max(1.0)).max(0.01);
        let candidate_h = (width / aspect).max(MIN_ITEM_CANVAS_SIZE);
        if (height - candidate_h).abs() > 0.5 {
            height = candidate_h;
            width = height * aspect;
            if handle.affects_left() {
                left = initial.right() - width;
            }
            if handle.affects_top() {
                top = initial.bottom() - height;
            }
        }
    }

    CanvasRect::new(left, top, width, height)
}

fn apply_direct_crop(
    handle: ResizeHandle,
    initial_rect: CanvasRect,
    initial_crop: CropRect,
    natural_size: [f32; 2],
    scale: [f32; 2],
    dx: f32,
    dy: f32,
) -> (CropRect, [f32; 2]) {
    let full_w = (natural_size[0] * scale[0].abs()).max(1.0);
    let full_h = (natural_size[1] * scale[1].abs()).max(1.0);
    let min_vis_x = (MIN_ITEM_CANVAS_SIZE / full_w).clamp(0.02, 0.90);
    let min_vis_y = (MIN_ITEM_CANVAS_SIZE / full_h).clamp(0.02, 0.90);

    let mut crop = initial_crop;
    let mut pos_x = initial_rect.x;
    let mut pos_y = initial_rect.y;

    if handle.affects_left() {
        let max_left = (1.0 - crop.right - min_vis_x).max(0.0);
        crop.left = (initial_crop.left + dx / full_w).clamp(0.0, max_left);
        pos_x = initial_rect.right() - full_w * (1.0 - crop.left - crop.right);
    }
    if handle.affects_right() {
        let max_right = (1.0 - crop.left - min_vis_x).max(0.0);
        crop.right = (initial_crop.right - dx / full_w).clamp(0.0, max_right);
    }
    if handle.affects_top() {
        let max_top = (1.0 - crop.bottom - min_vis_y).max(0.0);
        crop.top = (initial_crop.top + dy / full_h).clamp(0.0, max_top);
        pos_y = initial_rect.bottom() - full_h * (1.0 - crop.top - crop.bottom);
    }
    if handle.affects_bottom() {
        let max_bottom = (1.0 - crop.top - min_vis_y).max(0.0);
        crop.bottom = (initial_crop.bottom - dy / full_h).clamp(0.0, max_bottom);
    }

    (crop, [pos_x, pos_y])
}

/// Draws the central canvas preview and processes mouse selection, dragging, snapping, and cropping.
pub fn show_canvas_preview(
    ui: &mut egui::Ui,
    canvas: &CanvasConfig,
    scene: &mut Scene,
    size_lookup: &SourceSizeLookup,
    canvas_texture_id: egui::TextureId,
    selected_item_id: &mut Option<SourceId>,
    drag_state: &mut Option<CanvasDragState>,
) -> CanvasAction {
    let mut canvas_action = CanvasAction::None;
    let available = ui.available_rect_before_wrap();
    let screen_rect = fit_canvas_rect(available, canvas);

    // Subtle dark studio frame around the canvas output.
    ui.painter().rect_stroke(
        screen_rect.expand(1.0),
        2.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(55, 65, 81)),
        egui::StrokeKind::Outside,
    );

    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    ui.painter()
        .image(canvas_texture_id, screen_rect, uv, egui::Color32::WHITE);

    let response = ui.allocate_rect(screen_rect, egui::Sense::click_and_drag());
    let pointer_pos = response.hover_pos().or_else(|| {
        if response.dragged() {
            ui.input(|i| i.pointer.interact_pos())
        } else {
            None
        }
    });

    // Resolve natural sizes for items before mutating transforms.
    let natural_sizes: Vec<(SourceId, [f32; 2])> = scene
        .items
        .iter()
        .map(|item| (item.id, size_lookup.item_natural_size(item)))
        .collect();

    let natural_for = |id: SourceId| -> [f32; 2] {
        natural_sizes
            .iter()
            .find(|(entry_id, _)| *entry_id == id)
            .map_or([400.0, 300.0], |(_, size)| *size)
    };

    let compute_group_union = |scene_ref: &Scene, group_id: SourceId| -> Option<CanvasRect> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        for child in &scene_ref.items {
            if child.group_id == Some(group_id)
                && !matches!(child.kind, SourceKind::Group { .. })
                && scene_ref.is_effectively_visible(child)
            {
                let r = child.transform.canvas_rect(natural_for(child.id));
                min_x = min_x.min(r.x);
                min_y = min_y.min(r.y);
                max_x = max_x.max(r.right());
                max_y = max_y.max(r.bottom());
                any = true;
            }
        }
        any.then(|| {
            CanvasRect::new(
                min_x,
                min_y,
                (max_x - min_x).max(1.0),
                (max_y - min_y).max(1.0),
            )
        })
    };

    // Hit-test resize handles on the currently selected item first.
    let hovered_handle = selected_item_id.and_then(|sel_id| {
        let item = scene.find_item(sel_id)?;
        if matches!(item.kind, SourceKind::Group { .. })
            || !scene.is_effectively_visible(item)
            || scene.is_effectively_locked(item)
        {
            return None;
        }
        let pointer = pointer_pos?;
        let item_screen = canvas_rect_to_screen(
            item.transform.canvas_rect(natural_for(sel_id)),
            screen_rect,
            canvas,
        );
        ResizeHandle::ALL.into_iter().find(|handle| {
            handle.anchor_on_rect(item_screen).distance(pointer) <= HANDLE_HIT_RADIUS
        })
    });

    if let Some(handle) = hovered_handle {
        ui.ctx().set_cursor_icon(handle.cursor_icon());
    }

    // Begin drag or click selection on primary press.
    if response.drag_started_by(egui::PointerButton::Primary)
        && let Some(pointer) = ui.input(|i| {
            i.pointer
                .press_origin()
                .or_else(|| i.pointer.interact_pos())
        })
    {
        let pointer_canvas = screen_to_canvas(pointer, screen_rect, canvas);
        if let Some(handle) = hovered_handle
            && let Some(sel_id) = *selected_item_id
            && let Some(item) = scene.find_item(sel_id)
        {
            let nat = natural_for(sel_id);
            *drag_state = Some(CanvasDragState::Resize {
                item_id: sel_id,
                handle,
                start_pointer_canvas: pointer_canvas,
                initial_rect: item.transform.canvas_rect(nat),
                initial_crop: item.transform.crop,
                natural_size: nat,
            });
        } else if let Some(sel_id) = *selected_item_id
            && let Some(sel_item) = scene.find_item(sel_id)
            && matches!(sel_item.kind, SourceKind::Group { .. })
            && compute_group_union(scene, sel_id)
                .is_some_and(|r| r.contains(pointer_canvas[0], pointer_canvas[1]))
        {
            if !sel_item.locked {
                *drag_state = Some(CanvasDragState::MoveGroup {
                    group_id: sel_id,
                    last_pointer_canvas: pointer_canvas,
                });
            }
        } else if let Some(hit_item) = scene.items.iter().rev().find(|item| {
            !matches!(item.kind, SourceKind::Group { .. })
                && scene.is_effectively_visible(item)
                && item
                    .transform
                    .canvas_rect(natural_for(item.id))
                    .contains(pointer_canvas[0], pointer_canvas[1])
        }) {
            *selected_item_id = Some(hit_item.id);
            if !scene.is_effectively_locked(hit_item) {
                *drag_state = Some(CanvasDragState::Move {
                    item_id: hit_item.id,
                    start_pointer_canvas: pointer_canvas,
                    initial_position: hit_item.transform.position,
                });
            }
        } else {
            *selected_item_id = None;
            *drag_state = None;
        }
    } else if (response.clicked() || response.secondary_clicked())
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let pointer_canvas = screen_to_canvas(pointer, screen_rect, canvas);
        let hit = scene
            .items
            .iter()
            .rev()
            .find(|item| {
                !matches!(item.kind, SourceKind::Group { .. })
                    && scene.is_effectively_visible(item)
                    && item
                        .transform
                        .canvas_rect(natural_for(item.id))
                        .contains(pointer_canvas[0], pointer_canvas[1])
            })
            .map(|item| item.id);
        *selected_item_id = hit;
    }

    // Right-click context menu on selected source.
    if let Some(sel_id) = *selected_item_id {
        response.context_menu(|ui| {
            if ui.button("Ajuster à l'écran (Ctrl+F)").clicked() {
                canvas_action = CanvasAction::FitToCanvas(sel_id);
                ui.close();
            }
            if ui.button("Centrer sur le canevas").clicked() {
                canvas_action = CanvasAction::CenterInCanvas(sel_id);
                ui.close();
            }
            ui.separator();
            if ui.button("Monter d'un plan").clicked() {
                canvas_action = CanvasAction::MoveForward(sel_id);
                ui.close();
            }
            if ui.button("Descendre d'un plan").clicked() {
                canvas_action = CanvasAction::MoveBackward(sel_id);
                ui.close();
            }
            ui.separator();
            if ui.button("Réinitialiser la transformation").clicked() {
                canvas_action = CanvasAction::ResetTransform(sel_id);
                ui.close();
            }
            if ui.button("Supprimer la source").clicked() {
                canvas_action = CanvasAction::Remove(sel_id);
                ui.close();
            }
        });
    }

    let mut active_snap_x: Option<SnapGuide> = None;
    let mut active_snap_y: Option<SnapGuide> = None;
    let mut actively_cropping_handle: Option<ResizeHandle> = None;

    // Update active drag.
    if response.dragged_by(egui::PointerButton::Primary)
        && let Some(state) = *drag_state
        && let Some(pointer) = ui.input(|i| i.pointer.interact_pos())
    {
        let pointer_canvas = screen_to_canvas(pointer, screen_rect, canvas);
        let shift_held = ui.input(|i| i.modifiers.shift);
        let alt_held = ui.input(|i| i.modifiers.alt);
        let ctrl_held = ui.input(|i| i.modifiers.ctrl);

        match state {
            CanvasDragState::Move {
                item_id,
                start_pointer_canvas,
                initial_position,
            } => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                let nat = natural_for(item_id);
                if let Some(item) = scene.find_item_mut(item_id) {
                    let dx = pointer_canvas[0] - start_pointer_canvas[0];
                    let dy = pointer_canvas[1] - start_pointer_canvas[1];
                    let raw_x = initial_position[0] + dx;
                    let raw_y = initial_position[1] + dy;

                    if ctrl_held {
                        item.transform.position = [raw_x, raw_y];
                    } else {
                        let rect = item.transform.canvas_rect(nat);
                        let (snapped_x, gx) = snap_axis_1d(raw_x, rect.width, canvas.width as f32);
                        let (snapped_y, gy) =
                            snap_axis_1d(raw_y, rect.height, canvas.height as f32);
                        active_snap_x = gx;
                        active_snap_y = gy;
                        item.transform.position = [snapped_x, snapped_y];
                    }
                }
            }
            CanvasDragState::MoveGroup {
                group_id,
                last_pointer_canvas,
            } => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                let dx = pointer_canvas[0] - last_pointer_canvas[0];
                let dy = pointer_canvas[1] - last_pointer_canvas[1];
                for item in &mut scene.items {
                    if item.group_id == Some(group_id) && !item.locked {
                        item.transform.position[0] += dx;
                        item.transform.position[1] += dy;
                    }
                }
                *drag_state = Some(CanvasDragState::MoveGroup {
                    group_id,
                    last_pointer_canvas: pointer_canvas,
                });
            }
            CanvasDragState::Resize {
                item_id,
                handle,
                start_pointer_canvas,
                initial_rect,
                initial_crop,
                natural_size,
            } => {
                ui.ctx().set_cursor_icon(handle.cursor_icon());
                if let Some(item) = scene.find_item_mut(item_id) {
                    let dx = pointer_canvas[0] - start_pointer_canvas[0];
                    let dy = pointer_canvas[1] - start_pointer_canvas[1];
                    if alt_held {
                        actively_cropping_handle = Some(handle);
                        let (new_crop, new_pos) = apply_direct_crop(
                            handle,
                            initial_rect,
                            initial_crop,
                            natural_size,
                            item.transform.scale,
                            dx,
                            dy,
                        );
                        item.transform.crop = new_crop;
                        item.transform.position = new_pos;
                    } else {
                        let target = apply_resize(handle, initial_rect, dx, dy, shift_held);
                        item.transform.set_canvas_rect(natural_size, target);
                    }
                }
            }
        }
    }

    if response.drag_stopped() {
        *drag_state = None;
    }

    let overlay_painter = ui.painter_at(screen_rect.expand(HANDLE_SIZE));

    // Draw magnetic snap guides (cyan for edges, magenta for center axes).
    let sx = screen_rect.width() / canvas.width.max(1) as f32;
    let sy = screen_rect.height() / canvas.height.max(1) as f32;
    if let Some(gx) = active_snap_x {
        let screen_x = screen_rect.left() + gx.axis_pos_canvas * sx;
        let guide_color = if gx.is_center {
            egui::Color32::from_rgb(232, 121, 249)
        } else {
            egui::Color32::from_rgb(34, 211, 238)
        };
        overlay_painter.line_segment(
            [
                egui::pos2(screen_x, screen_rect.top()),
                egui::pos2(screen_x, screen_rect.bottom()),
            ],
            egui::Stroke::new(1.5, guide_color),
        );
    }
    if let Some(gy) = active_snap_y {
        let screen_y = screen_rect.top() + gy.axis_pos_canvas * sy;
        let guide_color = if gy.is_center {
            egui::Color32::from_rgb(232, 121, 249)
        } else {
            egui::Color32::from_rgb(34, 211, 238)
        };
        overlay_painter.line_segment(
            [
                egui::pos2(screen_rect.left(), screen_y),
                egui::pos2(screen_rect.right(), screen_y),
            ],
            egui::Stroke::new(1.5, guide_color),
        );
    }

    // Draw selection bounding box (green borders on cropped edges, OBS-style) and 8 handles.
    if let Some(sel_id) = *selected_item_id
        && let Some(item) = scene.find_item(sel_id)
        && scene.is_effectively_visible(item)
    {
        if matches!(item.kind, SourceKind::Group { .. }) {
            if let Some(group_rect) = compute_group_union(scene, sel_id) {
                let item_screen = canvas_rect_to_screen(group_rect, screen_rect, canvas);
                let grp_color = if item.locked {
                    egui::Color32::from_rgb(235, 175, 65)
                } else {
                    egui::Color32::from_rgb(168, 85, 247)
                };
                overlay_painter.rect_stroke(
                    item_screen,
                    2.0,
                    egui::Stroke::new(2.0, grp_color),
                    egui::StrokeKind::Outside,
                );
                overlay_painter.text(
                    egui::pos2(
                        item_screen.left(),
                        (item_screen.top() - 16.0).max(screen_rect.top()),
                    ),
                    egui::Align2::LEFT_TOP,
                    format!("📁 {}", item.name),
                    egui::FontId::proportional(11.0),
                    grp_color,
                );
            }
            return canvas_action;
        }
        let rect = item.transform.canvas_rect(natural_for(sel_id));
        let item_screen = canvas_rect_to_screen(rect, screen_rect, canvas);
        let default_accent = if scene.is_effectively_locked(item) {
            egui::Color32::from_rgb(235, 175, 65)
        } else {
            egui::Color32::from_rgb(56, 189, 248)
        };
        let crop_green = egui::Color32::from_rgb(34, 197, 94);

        let crop = item.transform.crop;
        let crop_left =
            crop.left > 1e-4 || actively_cropping_handle.is_some_and(ResizeHandle::affects_left);
        let crop_right =
            crop.right > 1e-4 || actively_cropping_handle.is_some_and(ResizeHandle::affects_right);
        let crop_top =
            crop.top > 1e-4 || actively_cropping_handle.is_some_and(ResizeHandle::affects_top);
        let crop_bottom = crop.bottom > 1e-4
            || actively_cropping_handle.is_some_and(ResizeHandle::affects_bottom);

        let edge_stroke = |is_cropped: bool| {
            if is_cropped {
                egui::Stroke::new(2.5, crop_green)
            } else {
                egui::Stroke::new(1.5, default_accent)
            }
        };

        overlay_painter.line_segment(
            [item_screen.left_top(), item_screen.right_top()],
            edge_stroke(crop_top),
        );
        overlay_painter.line_segment(
            [item_screen.right_top(), item_screen.right_bottom()],
            edge_stroke(crop_right),
        );
        overlay_painter.line_segment(
            [item_screen.left_bottom(), item_screen.right_bottom()],
            edge_stroke(crop_bottom),
        );
        overlay_painter.line_segment(
            [item_screen.left_top(), item_screen.left_bottom()],
            edge_stroke(crop_left),
        );

        if actively_cropping_handle.is_some() {
            overlay_painter.text(
                egui::pos2(
                    item_screen.left(),
                    (item_screen.top() - 16.0).max(screen_rect.top()),
                ),
                egui::Align2::LEFT_TOP,
                format!(
                    "ROGNAGE  G:{:.0}% D:{:.0}% H:{:.0}% B:{:.0}%",
                    crop.left * 100.0,
                    crop.right * 100.0,
                    crop.top * 100.0,
                    crop.bottom * 100.0
                ),
                egui::FontId::proportional(11.0),
                crop_green,
            );
        }

        if !scene.is_effectively_locked(item) {
            for handle in ResizeHandle::ALL {
                let center = handle.anchor_on_rect(item_screen);
                let handle_rect =
                    egui::Rect::from_center_size(center, egui::vec2(HANDLE_SIZE, HANDLE_SIZE));
                let is_crop_handle = (handle.affects_left() && crop_left)
                    || (handle.affects_right() && crop_right)
                    || (handle.affects_top() && crop_top)
                    || (handle.affects_bottom() && crop_bottom);
                let handle_stroke_color = if is_crop_handle {
                    crop_green
                } else {
                    default_accent
                };
                overlay_painter.rect_filled(handle_rect, 1.5, egui::Color32::WHITE);
                overlay_painter.rect_stroke(
                    handle_rect,
                    1.5,
                    egui::Stroke::new(1.5, handle_stroke_color),
                    egui::StrokeKind::Outside,
                );
            }
        }
    }

    canvas_action
}

/// Draws the read-only Live Program monitor used on the right half of Studio Mode.
pub fn show_program_monitor(
    ui: &mut egui::Ui,
    canvas: &CanvasConfig,
    program_texture_id: egui::TextureId,
) {
    let available = ui.available_rect_before_wrap();
    let screen_rect = fit_canvas_rect(available, canvas);

    ui.painter().rect_stroke(
        screen_rect.expand(1.0),
        2.0,
        egui::Stroke::new(1.5, egui::Color32::from_rgb(185, 28, 28)),
        egui::StrokeKind::Outside,
    );

    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    ui.painter()
        .image(program_texture_id, screen_rect, uv, egui::Color32::WHITE);
    ui.allocate_rect(screen_rect, egui::Sense::hover());
}

/// Draws a live Multiview grid of all project scenes allowing one-click scene switching.
pub fn show_multiview_grid(
    ui: &mut egui::Ui,
    project: &StudioProject,
    multiview_textures: &HashMap<SceneId, egui::TextureId>,
    program_scene_id: Option<SceneId>,
) -> Option<SceneId> {
    let mut clicked_scene = None;
    let scene_count = project.scenes.len().max(1);
    let cols = if scene_count <= 2 {
        scene_count
    } else if scene_count <= 4 {
        2
    } else if scene_count <= 9 {
        3
    } else {
        4
    };
    let aspect = project.canvas.aspect_ratio().max(0.1);
    let avail_w = ui.available_width().max(320.0);
    let spacing = 12.0_f32;
    let card_w = ((avail_w - spacing * (cols as f32 + 1.0)) / cols as f32).clamp(180.0, 520.0);
    let thumb_h = (card_w / aspect).clamp(90.0, 320.0);

    egui::ScrollArea::vertical()
        .id_salt("multiview_grid_scroll")
        .show(ui, |ui| {
            for row in project.scenes.chunks(cols) {
                ui.horizontal(|ui| {
                    for scene in row {
                        let is_program = program_scene_id == Some(scene.id);
                        let is_preview = project.active_scene_id == Some(scene.id);
                        let border_color = if is_program {
                            egui::Color32::from_rgb(239, 68, 68)
                        } else if is_preview {
                            egui::Color32::from_rgb(56, 189, 248)
                        } else {
                            egui::Color32::from_rgb(55, 65, 81)
                        };

                        egui::Frame::new()
                            .fill(egui::Color32::from_rgb(17, 21, 28))
                            .stroke(egui::Stroke::new(2.0, border_color))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::same(6))
                            .show(ui, |ui| {
                                ui.set_width(card_w);
                                let thumb_size = egui::vec2(card_w - 12.0, thumb_h);
                                let (thumb_rect, resp) =
                                    ui.allocate_exact_size(thumb_size, egui::Sense::click());
                                if let Some(&tex_id) = multiview_textures.get(&scene.id) {
                                    let uv = egui::Rect::from_min_max(
                                        egui::pos2(0.0, 0.0),
                                        egui::pos2(1.0, 1.0),
                                    );
                                    ui.painter().image(
                                        tex_id,
                                        thumb_rect,
                                        uv,
                                        egui::Color32::WHITE,
                                    );
                                } else {
                                    ui.painter().rect_filled(
                                        thumb_rect,
                                        2.0,
                                        egui::Color32::from_gray(22),
                                    );
                                }
                                if resp.clicked() {
                                    clicked_scene = Some(scene.id);
                                }

                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    if ui.selectable_label(is_preview, &scene.name).clicked() {
                                        clicked_scene = Some(scene.id);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if is_program {
                                                ui.colored_label(
                                                    egui::Color32::from_rgb(248, 113, 113),
                                                    "LIVE",
                                                );
                                            } else if is_preview {
                                                ui.colored_label(
                                                    egui::Color32::from_rgb(56, 189, 248),
                                                    "APERÇU",
                                                );
                                            }
                                            ui.weak(format!("{} src", scene.items.len()));
                                        },
                                    );
                                });
                            });
                    }
                });
                ui.add_space(8.0);
            }
        });

    clicked_scene
}
