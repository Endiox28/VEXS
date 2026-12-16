//! 2D spatial transforms, cropping, and canvas geometry helpers.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

/// Axis-aligned rectangle in canvas pixel space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanvasRect {
    /// Left edge X coordinate in canvas pixels.
    pub x: f32,
    /// Top edge Y coordinate in canvas pixels.
    pub y: f32,
    /// Width in canvas pixels.
    pub width: f32,
    /// Height in canvas pixels.
    pub height: f32,
}

impl CanvasRect {
    /// Creates a new rectangle from origin and extent.
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns the right edge X coordinate.
    #[must_use]
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    /// Returns the bottom edge Y coordinate.
    #[must_use]
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    /// Returns `true` if the point `(px, py)` lies inside this rectangle.
    #[must_use]
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.right() && py >= self.y && py <= self.bottom()
    }
}

/// Normalized edge crop fractions in `[0.0, 1.0)`.
///
/// Each field specifies the fraction of the source texture trimmed from that edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CropRect {
    /// Fraction cropped from the left edge (`0.0` = no crop).
    pub left: f32,
    /// Fraction cropped from the top edge (`0.0` = no crop).
    pub top: f32,
    /// Fraction cropped from the right edge (`0.0` = no crop).
    pub right: f32,
    /// Fraction cropped from the bottom edge (`0.0` = no crop).
    pub bottom: f32,
}

impl Default for CropRect {
    fn default() -> Self {
        Self::NONE
    }
}

impl CropRect {
    /// Zero cropping on all four edges.
    pub const NONE: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    /// Validates that all crop fractions are finite, non-negative, and leave a non-empty region.
    pub fn validate(self) -> Result<()> {
        let edges = [
            ("left", self.left),
            ("top", self.top),
            ("right", self.right),
            ("bottom", self.bottom),
        ];
        for (name, val) in edges {
            if !val.is_finite() || !(0.0..1.0).contains(&val) {
                return Err(CoreError::InvalidTransform(format!(
                    "crop.{name} must be finite and in [0.0, 1.0), got {val}"
                )));
            }
        }
        if self.left + self.right >= 1.0 {
            return Err(CoreError::InvalidTransform(format!(
                "horizontal crop (left {} + right {}) must be < 1.0",
                self.left, self.right
            )));
        }
        if self.top + self.bottom >= 1.0 {
            return Err(CoreError::InvalidTransform(format!(
                "vertical crop (top {} + bottom {}) must be < 1.0",
                self.top, self.bottom
            )));
        }
        Ok(())
    }

    /// Returns the remaining normalized width fraction after horizontal cropping.
    #[must_use]
    pub fn visible_width_fraction(self) -> f32 {
        (1.0 - self.left - self.right).max(0.0)
    }

    /// Returns the remaining normalized height fraction after vertical cropping.
    #[must_use]
    pub fn visible_height_fraction(self) -> f32 {
        (1.0 - self.top - self.bottom).max(0.0)
    }

    /// Returns UV bounds `[u_min, v_min, u_max, v_max]` for GPU sampling.
    #[must_use]
    pub fn uv_bounds(self) -> [f32; 4] {
        [self.left, self.top, 1.0 - self.right, 1.0 - self.bottom]
    }
}

/// 2D placement, scaling, rotation, cropping, and opacity for a scene item.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Transform2D {
    /// Top-left position in canvas pixel coordinates `[x, y]`.
    pub position: [f32; 2],
    /// Multiplicative scale `[sx, sy]` applied after cropping.
    pub scale: [f32; 2],
    /// Clockwise rotation in degrees around the item's center.
    pub rotation_deg: f32,
    /// Normalized edge crop applied to the source texture.
    pub crop: CropRect,
    /// Opacity multiplier in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Flip horizontally.
    pub flip_x: bool,
    /// Flip vertically.
    pub flip_y: bool,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation_deg: 0.0,
            crop: CropRect::NONE,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
        }
    }
}

impl Transform2D {
    /// Validates finite coordinates, positive scale, valid crop, and clamped opacity.
    pub fn validate(&self) -> Result<()> {
        if !self.position[0].is_finite() || !self.position[1].is_finite() {
            return Err(CoreError::InvalidTransform(
                "position components must be finite".to_owned(),
            ));
        }
        if !self.scale[0].is_finite()
            || !self.scale[1].is_finite()
            || self.scale[0] <= 0.0
            || self.scale[1] <= 0.0
        {
            return Err(CoreError::InvalidTransform(format!(
                "scale components must be finite and > 0.0, got {:?}",
                self.scale
            )));
        }
        if !self.rotation_deg.is_finite() {
            return Err(CoreError::InvalidTransform(
                "rotation_deg must be finite".to_owned(),
            ));
        }
        if !self.opacity.is_finite() || !(0.0..=1.0).contains(&self.opacity) {
            return Err(CoreError::InvalidTransform(format!(
                "opacity must be finite and in [0.0, 1.0], got {}",
                self.opacity
            )));
        }
        self.crop.validate()
    }

    /// Computes the axis-aligned bounding rectangle on the canvas given the source's natural size.
    #[must_use]
    pub fn canvas_rect(&self, natural_size: [f32; 2]) -> CanvasRect {
        let width = natural_size[0] * self.crop.visible_width_fraction() * self.scale[0];
        let height = natural_size[1] * self.crop.visible_height_fraction() * self.scale[1];
        CanvasRect::new(self.position[0], self.position[1], width, height)
    }

    /// Updates `position` and `scale` so that the item matches `target` on the canvas.
    ///
    /// Minimum size is clamped to `1.0` pixel on each axis to prevent degenerate zero scales.
    pub fn set_canvas_rect(&mut self, natural_size: [f32; 2], target: CanvasRect) {
        let base_w = (natural_size[0] * self.crop.visible_width_fraction()).max(1.0);
        let base_h = (natural_size[1] * self.crop.visible_height_fraction()).max(1.0);
        self.position = [target.x, target.y];
        self.scale = [
            (target.width.max(1.0)) / base_w,
            (target.height.max(1.0)) / base_h,
        ];
    }

    /// Centers and fits the source proportionally inside a canvas of size `[canvas_w, canvas_h]`.
    pub fn fit_to_canvas(&mut self, natural_size: [f32; 2], canvas_size: [f32; 2]) {
        let cropped_w = (natural_size[0] * self.crop.visible_width_fraction()).max(1.0);
        let cropped_h = (natural_size[1] * self.crop.visible_height_fraction()).max(1.0);
        let factor = (canvas_size[0] / cropped_w)
            .min(canvas_size[1] / cropped_h)
            .max(0.01);
        let fitted_w = cropped_w * factor;
        let fitted_h = cropped_h * factor;
        self.scale = [factor, factor];
        self.position = [
            (canvas_size[0] - fitted_w) * 0.5,
            (canvas_size[1] - fitted_h) * 0.5,
        ];
    }

    /// Centers the item without changing its current scale inside `[canvas_w, canvas_h]`.
    pub fn center_in_canvas(&mut self, natural_size: [f32; 2], canvas_size: [f32; 2]) {
        let rect = self.canvas_rect(natural_size);
        self.position = [
            (canvas_size[0] - rect.width) * 0.5,
            (canvas_size[1] - rect.height) * 0.5,
        ];
    }
}
