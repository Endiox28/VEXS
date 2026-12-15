//! Embedded application logo decoding and fallback handling.

use eframe::egui;
use image::imageops::FilterType;
use mantis_platform::{TrayIconData, default_tray_icon_rgba};
use tracing::warn;

/// Embedded bytes of the official MantisStudio logo (`assets/logo.png`).
const EMBEDDED_LOGO_BYTES: &[u8] = include_bytes!("../../../assets/logo.png");

/// Pre-decoded RGBA8 logo buffers ready for window icons, tray icons, and `egui` textures.
#[derive(Clone)]
pub struct StudioLogo {
    /// 64×64 RGBA8 pixels used for the native OS window and tray icons.
    pub icon_rgba: Vec<u8>,
    /// Dimension of `icon_rgba` in pixels.
    pub icon_size: u32,
    /// 128×128 RGBA8 pixels used for crisp toolbar and modal rendering.
    pub ui_rgba: Vec<u8>,
    /// Dimension of `ui_rgba` in pixels.
    pub ui_size: u32,
}

impl StudioLogo {
    /// Decodes `assets/logo.png` embedded in the binary, falling back cleanly on error.
    #[must_use]
    pub fn load_embedded() -> Self {
        match image::load_from_memory(EMBEDDED_LOGO_BYTES) {
            Ok(decoded) => {
                let icon_img = decoded
                    .resize_exact(64, 64, FilterType::Lanczos3)
                    .to_rgba8();
                let ui_img = decoded
                    .resize_exact(128, 128, FilterType::Lanczos3)
                    .to_rgba8();
                Self {
                    icon_rgba: icon_img.into_raw(),
                    icon_size: 64,
                    ui_rgba: ui_img.into_raw(),
                    ui_size: 128,
                }
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "failed to decode embedded assets/logo.png; using procedural fallback icon"
                );
                Self {
                    icon_rgba: default_tray_icon_rgba(64),
                    icon_size: 64,
                    ui_rgba: default_tray_icon_rgba(128),
                    ui_size: 128,
                }
            }
        }
    }

    /// Converts the icon buffer into [`egui::IconData`] for [`egui::ViewportBuilder::with_icon`].
    #[must_use]
    pub fn to_viewport_icon(&self) -> egui::IconData {
        egui::IconData {
            rgba: self.icon_rgba.clone(),
            width: self.icon_size,
            height: self.icon_size,
        }
    }

    /// Converts the icon buffer into [`TrayIconData`] for the OS tray backend.
    #[must_use]
    pub fn to_tray_icon(&self) -> TrayIconData {
        TrayIconData {
            rgba: self.icon_rgba.clone(),
            width: self.icon_size,
            height: self.icon_size,
        }
    }

    /// Registers the UI logo texture in `egui` for toolbar and About modal rendering.
    pub fn register_egui_texture(&self, ctx: &egui::Context) -> egui::TextureHandle {
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [self.ui_size as usize, self.ui_size as usize],
            &self.ui_rgba,
        );
        ctx.load_texture("mantis_studio_logo", image, egui::TextureOptions::LINEAR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_logo_decodes_cleanly_with_expected_buffers() {
        assert!(image::load_from_memory(EMBEDDED_LOGO_BYTES).is_ok());
        let logo = StudioLogo::load_embedded();
        assert_eq!(logo.icon_rgba.len(), 64 * 64 * 4);
        assert_eq!(logo.ui_rgba.len(), 128 * 128 * 4);
        let tray = logo.to_tray_icon();
        assert_eq!(tray.width, 64);
        assert_eq!(tray.height, 64);
    }
}
