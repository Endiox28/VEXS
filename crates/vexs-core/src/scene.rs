//! Scene graph, source definitions, and item ordering.

use std::collections::HashSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::id::{SceneId, SourceId};
use crate::transform::Transform2D;

/// Target types offered by the desktop screencast portal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenCaptureTarget {
    /// Allow choosing either a monitor or an application window.
    #[default]
    MonitorAndWindow,
    /// Restrict portal picker to monitors.
    Monitor,
    /// Restrict portal picker to application windows.
    Window,
}

/// Kind and configuration of a visual source in a scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceKind {
    /// Static image file loaded from disk (PNG, JPEG, WebP).
    Image {
        /// Path to the image file.
        path: PathBuf,
    },
    /// Solid RGBA color source.
    Color {
        /// Linear or sRGB color channels `[r, g, b, a]` in `[0.0, 1.0]`.
        rgba: [f32; 4],
    },
    /// Hollow rectangular border/frame overlay (e.g. webcam frame).
    Frame {
        /// Border color `[r, g, b, a]` in `[0.0, 1.0]`.
        rgba: [f32; 4],
        /// Natural pixel dimensions `[width, height]`.
        #[serde(default = "default_frame_size")]
        size: [u32; 2],
        /// Border stroke thickness in pixels.
        #[serde(default = "default_border_thickness")]
        border_thickness: f32,
        /// Corner radius in pixels.
        #[serde(default)]
        corner_radius: f32,
    },
    /// Vector-rasterized text overlay with optional drop shadow and watched `.txt` file source.
    Text {
        /// Static text content rendered when `read_from_file` is `false`.
        #[serde(default = "default_text_content")]
        text: String,
        /// Font size in pixels (`8.0..=300.0`).
        #[serde(default = "default_font_size")]
        font_size: f32,
        /// Foreground text color `[r, g, b, a]` in `[0.0, 1.0]`.
        #[serde(default = "default_white_rgba")]
        color: [f32; 4],
        /// Whether to draw a soft dark drop shadow behind characters.
        #[serde(default = "default_true")]
        drop_shadow: bool,
        /// Drop shadow RGBA color.
        #[serde(default = "default_shadow_rgba")]
        shadow_color: [f32; 4],
        /// Use monospace font (`Hack`) instead of proportional sans (`Ubuntu`).
        #[serde(default)]
        monospace: bool,
        /// Read and dynamically reload text contents from `file_path`.
        #[serde(default)]
        read_from_file: bool,
        /// Optional path to a local `.txt` file watched for dynamic overlays.
        #[serde(default)]
        file_path: Option<PathBuf>,
    },
    /// OS desktop/window capture (on Linux: XDG Desktop Portal + PipeWire).
    ScreenCapture {
        /// Persistent portal restore token to reconnect without prompting again when supported.
        #[serde(default)]
        restore_token: Option<String>,
        /// Whether the mouse cursor should be embedded in the captured frames.
        #[serde(default = "default_true")]
        show_cursor: bool,
        /// Portal source selection filter.
        #[serde(default)]
        target: ScreenCaptureTarget,
    },
    /// Local camera / webcam capture device (on Linux: V4L2).
    Webcam {
        /// Zero-based device index discovered by the platform backend.
        #[serde(default)]
        device_index: u32,
        /// Human-readable device name.
        #[serde(default)]
        device_name: String,
        /// Preferred capture width in pixels.
        #[serde(default = "default_webcam_width")]
        preferred_width: u32,
        /// Preferred capture height in pixels.
        #[serde(default = "default_webcam_height")]
        preferred_height: u32,
        /// Preferred capture frame rate in frames per second.
        #[serde(default = "default_webcam_fps")]
        preferred_fps: u32,
    },
    /// Embedded nested reference to another [`Scene`] in the same project.
    NestedScene {
        /// Identifier of the referenced child scene.
        scene_id: SceneId,
    },
    /// Local video/audio media file decoded via FFmpeg (supports alpha in WebM/MKV).
    MediaFile {
        /// Path to the local media file.
        path: PathBuf,
        /// Loop playback automatically upon reaching end-of-stream.
        #[serde(default = "default_true")]
        looping: bool,
        /// Whether playback is currently running.
        #[serde(default = "default_true")]
        playing: bool,
    },
    /// Collapsible folder grouping child sources inside the scene.
    Group {
        /// Whether child sources are expanded in the Sources panel.
        #[serde(default = "default_true")]
        expanded: bool,
    },
}

const fn default_webcam_width() -> u32 {
    1280
}

const fn default_webcam_height() -> u32 {
    720
}

const fn default_webcam_fps() -> u32 {
    30
}

const fn default_frame_size() -> [u32; 2] {
    [480, 270]
}

const fn default_border_thickness() -> f32 {
    6.0
}

fn default_text_content() -> String {
    "VEXS".to_owned()
}

const fn default_font_size() -> f32 {
    48.0
}

const fn default_white_rgba() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

const fn default_shadow_rgba() -> [f32; 4] {
    [0.0, 0.0, 0.0, 0.78]
}

const fn default_chroma_key_rgb() -> [f32; 3] {
    [0.0, 0.72, 0.25]
}

const fn default_chroma_similarity() -> f32 {
    0.18
}

const fn default_chroma_smoothness() -> f32 {
    0.08
}

const fn default_chroma_spill() -> f32 {
    0.35
}

const fn default_one() -> f32 {
    1.0
}

const fn default_border_radius() -> f32 {
    24.0
}

const fn default_accent_rgba() -> [f32; 4] {
    [0.2, 0.85, 0.65, 1.0]
}

const fn default_shadow_rgba_soft() -> [f32; 4] {
    [0.0, 0.0, 0.0, 0.65]
}

/// Real-time GPU video filter applied in the compositor fragment shader.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VideoFilter {
    /// Chroma Key background removal (green/blue/custom screen).
    ChromaKey {
        /// Whether this filter is active.
        #[serde(default = "default_true")]
        enabled: bool,
        /// Key color RGB channels in `[0.0, 1.0]`.
        #[serde(default = "default_chroma_key_rgb")]
        key_color: [f32; 3],
        /// Chrominance similarity threshold in `[0.01, 0.8]`.
        #[serde(default = "default_chroma_similarity")]
        similarity: f32,
        /// Alpha edge feathering / smoothness in `[0.001, 0.4]`.
        #[serde(default = "default_chroma_smoothness")]
        smoothness: f32,
        /// Desaturation spill reduction factor in `[0.0, 1.0]`.
        #[serde(default = "default_chroma_spill")]
        spill_reduction: f32,
    },
    /// Color grading adjustments: brightness, contrast, saturation, gamma.
    ColorCorrection {
        /// Whether this filter is active.
        #[serde(default = "default_true")]
        enabled: bool,
        /// Additive brightness offset in `[-1.0, 1.0]`.
        #[serde(default)]
        brightness: f32,
        /// Contrast multiplier in `[0.0, 3.0]`.
        #[serde(default = "default_one")]
        contrast: f32,
        /// Saturation multiplier in `[0.0, 3.0]`.
        #[serde(default = "default_one")]
        saturation: f32,
        /// Gamma exponent in `[0.2, 3.0]`.
        #[serde(default = "default_one")]
        gamma: f32,
    },
    /// Rounded corners, border stroke, and optional soft drop shadow in destination pixels.
    RoundedMask {
        /// Whether this filter is active.
        #[serde(default = "default_true")]
        enabled: bool,
        /// Corner radius in pixels (`>= 0.0`).
        #[serde(default = "default_border_radius")]
        border_radius: f32,
        /// Optional border stroke thickness in pixels (`0.0` disables border).
        #[serde(default)]
        border_thickness: f32,
        /// Border stroke RGBA color.
        #[serde(default = "default_white_rgba")]
        border_color: [f32; 4],
        /// Drop shadow `[offset_x, offset_y]` in pixels (`[0.0, 0.0]` disables shadow).
        #[serde(default)]
        shadow_offset: [f32; 2],
        /// Drop shadow softness/blur radius in pixels.
        #[serde(default)]
        shadow_blur: f32,
        /// Drop shadow RGBA color.
        #[serde(default = "default_shadow_rgba_soft")]
        shadow_color: [f32; 4],
    },
    /// Custom user-authored `.wgsl` fragment shader filter with hot-reloadable parameters.
    CustomShader {
        /// Whether this filter is active.
        #[serde(default = "default_true")]
        enabled: bool,
        /// Path to the external `.wgsl` shader file (`@fragment fn fs_filter(...)`).
        #[serde(default)]
        shader_path: Option<PathBuf>,
        /// Generic intensity multiplier passed to shader uniforms (`[0.0, 4.0]`).
        #[serde(default = "default_one")]
        intensity: f32,
        /// Generic angle parameter in degrees (`[-360.0, 360.0]`).
        #[serde(default)]
        angle_deg: f32,
        /// Accent/tint RGBA parameter passed to shader uniforms.
        #[serde(default = "default_accent_rgba")]
        color: [f32; 4],
    },
}

impl VideoFilter {
    /// Creates a rounded-corner filter with zero border and shadow.
    #[must_use]
    pub const fn rounded_mask(border_radius: f32) -> Self {
        Self::RoundedMask {
            enabled: true,
            border_radius,
            border_thickness: 0.0,
            border_color: default_white_rgba(),
            shadow_offset: [0.0, 0.0],
            shadow_blur: 0.0,
            shadow_color: default_shadow_rgba_soft(),
        }
    }

    /// Returns `true` when this filter is active in the GPU stack.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        match *self {
            Self::ChromaKey { enabled, .. }
            | Self::ColorCorrection { enabled, .. }
            | Self::RoundedMask { enabled, .. }
            | Self::CustomShader { enabled, .. } => enabled,
        }
    }

    /// Validates finite bounds for this filter's parameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::ChromaKey {
                key_color,
                similarity,
                smoothness,
                spill_reduction,
                ..
            } => {
                for &c in key_color {
                    if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                        return Err(CoreError::InvalidConfig(format!(
                            "chroma key channel must be in [0.0, 1.0], got {c}"
                        )));
                    }
                }
                if !similarity.is_finite()
                    || !(0.0..=1.0).contains(similarity)
                    || !smoothness.is_finite()
                    || !(0.0..=1.0).contains(smoothness)
                    || !spill_reduction.is_finite()
                    || !(0.0..=1.0).contains(spill_reduction)
                {
                    return Err(CoreError::InvalidConfig(
                        "chroma key thresholds must be finite and in [0.0, 1.0]".to_owned(),
                    ));
                }
            }
            Self::ColorCorrection {
                brightness,
                contrast,
                saturation,
                gamma,
                ..
            } => {
                if !brightness.is_finite()
                    || !contrast.is_finite()
                    || !saturation.is_finite()
                    || !gamma.is_finite()
                    || *gamma <= 0.05
                    || *contrast < 0.0
                    || *saturation < 0.0
                {
                    return Err(CoreError::InvalidConfig(
                        "invalid color correction parameters".to_owned(),
                    ));
                }
            }
            Self::RoundedMask {
                border_radius,
                border_thickness,
                border_color,
                shadow_offset,
                shadow_blur,
                shadow_color,
                ..
            } => {
                if !border_radius.is_finite()
                    || *border_radius < 0.0
                    || !border_thickness.is_finite()
                    || *border_thickness < 0.0
                    || !shadow_blur.is_finite()
                    || *shadow_blur < 0.0
                    || !shadow_offset[0].is_finite()
                    || !shadow_offset[1].is_finite()
                {
                    return Err(CoreError::InvalidConfig(format!(
                        "rounded mask geometry must be finite and >= 0.0, got radius={border_radius}"
                    )));
                }
                validate_rgba(*border_color)?;
                validate_rgba(*shadow_color)?;
            }
            Self::CustomShader {
                intensity,
                angle_deg,
                color,
                ..
            } => {
                if !intensity.is_finite() || !angle_deg.is_finite() {
                    return Err(CoreError::InvalidConfig(
                        "custom shader intensity and angle_deg must be finite".to_owned(),
                    ));
                }
                validate_rgba(*color)?;
            }
        }
        Ok(())
    }

    /// Human-readable French name for UI display.
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self {
            Self::ChromaKey { .. } => "Chroma Key (Fond vert / bleu)",
            Self::ColorCorrection { .. } => "Correction colorimétrique",
            Self::RoundedMask { .. } => "Coins arrondis / Bordure / Ombre",
            Self::CustomShader { .. } => "Shader .wgsl personnalisé",
        }
    }
}

/// A single placed source instance inside a [`Scene`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneItem {
    /// Unique identifier for this scene item.
    pub id: SourceId,
    /// Display name shown in the Sources panel.
    pub name: String,
    /// Underlying visual source configuration.
    pub kind: SourceKind,
    /// 2D transform, crop, and opacity on the canvas.
    #[serde(default)]
    pub transform: Transform2D,
    /// Ordered GPU video filter stack applied to this source.
    #[serde(default)]
    pub filters: Vec<VideoFilter>,
    /// Optional parent folder (`SourceKind::Group`) containing this item.
    #[serde(default)]
    pub group_id: Option<SourceId>,
    /// Whether this item is rendered during compositing.
    #[serde(default = "default_true")]
    pub visible: bool,
    /// Whether interactive drag/resize is locked in the UI.
    #[serde(default)]
    pub locked: bool,
}

const fn default_true() -> bool {
    true
}

impl SceneItem {
    /// Creates a new visible, unlocked scene item with default transform.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: SourceKind) -> Self {
        Self {
            id: SourceId::new(),
            name: name.into(),
            kind,
            transform: Transform2D::default(),
            filters: Vec::new(),
            group_id: None,
            visible: true,
            locked: false,
        }
    }

    /// Validates this item's name, transform, and source-specific parameters.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CoreError::InvalidConfig(format!(
                "source item {} cannot have an empty name",
                self.id
            )));
        }
        self.transform.validate()?;
        for filter in &self.filters {
            filter.validate()?;
        }
        match &self.kind {
            SourceKind::Color { rgba } => {
                validate_rgba(*rgba)?;
            }
            SourceKind::Frame {
                rgba,
                size,
                border_thickness,
                corner_radius,
            } => {
                validate_rgba(*rgba)?;
                if size[0] == 0 || size[1] == 0 {
                    return Err(CoreError::InvalidConfig(format!(
                        "frame size must be > 0, got {}x{}",
                        size[0], size[1]
                    )));
                }
                if !border_thickness.is_finite()
                    || *border_thickness < 1.0
                    || !corner_radius.is_finite()
                    || *corner_radius < 0.0
                {
                    return Err(CoreError::InvalidConfig(format!(
                        "invalid frame geometry: thickness={border_thickness}, radius={corner_radius}"
                    )));
                }
            }
            SourceKind::Text {
                font_size,
                color,
                shadow_color,
                ..
            } => {
                validate_rgba(*color)?;
                validate_rgba(*shadow_color)?;
                if !font_size.is_finite() || !(8.0..=300.0).contains(font_size) {
                    return Err(CoreError::InvalidConfig(format!(
                        "text font_size must be finite and in [8.0, 300.0], got {font_size}"
                    )));
                }
            }
            SourceKind::Webcam {
                preferred_width,
                preferred_height,
                preferred_fps,
                ..
            } => {
                if *preferred_width == 0 || *preferred_height == 0 || *preferred_fps == 0 {
                    return Err(CoreError::InvalidConfig(format!(
                        "webcam capture settings must be > 0, got {}x{} @ {} fps",
                        preferred_width, preferred_height, preferred_fps
                    )));
                }
            }
            SourceKind::Image { .. }
            | SourceKind::ScreenCapture { .. }
            | SourceKind::NestedScene { .. }
            | SourceKind::MediaFile { .. }
            | SourceKind::Group { .. } => {}
        }
        Ok(())
    }
}

fn validate_rgba(rgba: [f32; 4]) -> Result<()> {
    for channel in rgba {
        if !channel.is_finite() || !(0.0..=1.0).contains(&channel) {
            return Err(CoreError::InvalidConfig(format!(
                "color channel must be finite and in [0.0, 1.0], got {channel}"
            )));
        }
    }
    Ok(())
}

/// Ordered collection of [`SceneItem`] layers rendered back-to-front.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    /// Unique identifier for this scene.
    pub id: SceneId,
    /// Display name shown in the Scenes panel.
    pub name: String,
    /// Items ordered from backmost (`index 0`) to frontmost (`last`).
    #[serde(default)]
    pub items: Vec<SceneItem>,
    /// Ordered GPU video filter stack applied across the composited scene.
    #[serde(default)]
    pub filters: Vec<VideoFilter>,
}

impl Scene {
    /// Creates an empty scene with the given display name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: SceneId::new(),
            name: name.into(),
            items: Vec::new(),
            filters: Vec::new(),
        }
    }

    /// Appends a source item on top of the z-order stack and returns its [`SourceId`].
    pub fn add_item(&mut self, item: SceneItem) -> SourceId {
        let id = item.id;
        self.items.push(item);
        id
    }

    /// Removes and returns the item with `id` (if a folder group is removed, its children are ungrouped).
    pub fn remove_item(&mut self, id: SourceId) -> Result<SceneItem> {
        let index = self
            .items
            .iter()
            .position(|item| item.id == id)
            .ok_or(CoreError::SourceNotFound(id))?;
        let removed = self.items.remove(index);
        if matches!(removed.kind, SourceKind::Group { .. }) {
            for child in &mut self.items {
                if child.group_id == Some(id) {
                    child.group_id = None;
                }
            }
        }
        Ok(removed)
    }

    /// Creates a new [`SourceKind::Group`] folder and assigns `member_ids` as its children.
    pub fn create_group(&mut self, name: impl Into<String>, member_ids: &[SourceId]) -> SourceId {
        let group = SceneItem::new(name, SourceKind::Group { expanded: true });
        let group_id = group.id;
        for item in &mut self.items {
            if member_ids.contains(&item.id) && !matches!(item.kind, SourceKind::Group { .. }) {
                item.group_id = Some(group_id);
            }
        }
        self.items.push(group);
        group_id
    }

    /// Detaches all children of `group_id` and removes the folder item itself.
    pub fn ungroup(&mut self, group_id: SourceId) -> Result<SceneItem> {
        for item in &mut self.items {
            if item.group_id == Some(group_id) {
                item.group_id = None;
            }
        }
        self.remove_item(group_id)
    }

    /// Returns `true` when `item` and its parent group (if any) are both visible.
    #[must_use]
    pub fn is_effectively_visible(&self, item: &SceneItem) -> bool {
        if !item.visible {
            return false;
        }
        if let Some(gid) = item.group_id
            && let Some(group) = self.find_item(gid)
        {
            return group.visible;
        }
        true
    }

    /// Returns `true` when `item` or its parent group (if any) is locked.
    #[must_use]
    pub fn is_effectively_locked(&self, item: &SceneItem) -> bool {
        if item.locked {
            return true;
        }
        if let Some(gid) = item.group_id
            && let Some(group) = self.find_item(gid)
        {
            return group.locked;
        }
        false
    }

    /// Finds an item by [`SourceId`].
    #[must_use]
    pub fn find_item(&self, id: SourceId) -> Option<&SceneItem> {
        self.items.iter().find(|item| item.id == id)
    }

    /// Finds a mutable item by [`SourceId`].
    #[must_use]
    pub fn find_item_mut(&mut self, id: SourceId) -> Option<&mut SceneItem> {
        self.items.iter_mut().find(|item| item.id == id)
    }

    /// Moves an item one layer closer to the front (higher index).
    pub fn move_item_forward(&mut self, id: SourceId) -> Result<bool> {
        let index = self
            .items
            .iter()
            .position(|item| item.id == id)
            .ok_or(CoreError::SourceNotFound(id))?;
        if index + 1 >= self.items.len() {
            return Ok(false);
        }
        self.items.swap(index, index + 1);
        Ok(true)
    }

    /// Moves an item one layer closer to the back (lower index).
    pub fn move_item_backward(&mut self, id: SourceId) -> Result<bool> {
        let index = self
            .items
            .iter()
            .position(|item| item.id == id)
            .ok_or(CoreError::SourceNotFound(id))?;
        if index == 0 {
            return Ok(false);
        }
        self.items.swap(index, index - 1);
        Ok(true)
    }

    /// Validates scene metadata, item uniqueness, and every child item.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CoreError::InvalidConfig(format!(
                "scene {} cannot have an empty name",
                self.id
            )));
        }
        for filter in &self.filters {
            filter.validate()?;
        }
        let mut seen_ids = HashSet::with_capacity(self.items.len());
        let mut group_ids = HashSet::new();
        for item in &self.items {
            if !seen_ids.insert(item.id) {
                return Err(CoreError::DuplicateId(item.id.to_string()));
            }
            if matches!(item.kind, SourceKind::Group { .. }) {
                group_ids.insert(item.id);
            }
            item.validate()?;
        }
        for item in &self.items {
            if let Some(gid) = item.group_id
                && (!group_ids.contains(&gid) || matches!(item.kind, SourceKind::Group { .. }))
            {
                return Err(CoreError::InvalidConfig(format!(
                    "item {} references invalid parent group {gid}",
                    item.id
                )));
            }
        }
        Ok(())
    }
}
