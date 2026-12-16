//! Global hotkey registration with graceful fallback on Wayland environments.

use std::str::FromStr;

use eframe::egui;
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use tracing::{info, warn};

/// Status of the Replay Buffer hotkey binding.
#[derive(Debug, Clone)]
pub enum HotkeyStatus {
    /// Registered system-wide via X11 / XWayland.
    GlobalActive(String),
    /// Global hook unavailable (e.g. pure Wayland); in-window shortcut remains active.
    LocalFallback { shortcut: String, reason: String },
}

/// Manages the global hotkey for triggering Replay Buffer saves on the fly.
pub struct HotkeyService {
    manager: Option<GlobalHotKeyManager>,
    registered: Option<HotKey>,
    shortcut_label: String,
    status: HotkeyStatus,
}

impl HotkeyService {
    /// Initializes `GlobalHotKeyManager` and registers `shortcut` (e.g. `"Ctrl+Shift+R"`).
    #[must_use]
    pub fn new(shortcut: &str) -> Self {
        let mut service = match GlobalHotKeyManager::new() {
            Ok(manager) => Self {
                manager: Some(manager),
                registered: None,
                shortcut_label: shortcut.to_owned(),
                status: HotkeyStatus::LocalFallback {
                    shortcut: shortcut.to_owned(),
                    reason: "non enregistré".to_owned(),
                },
            },
            Err(err) => {
                warn!(error = %err, "global-hotkey unavailable (Wayland restriction or missing X11); using in-window shortcut");
                Self {
                    manager: None,
                    registered: None,
                    shortcut_label: shortcut.to_owned(),
                    status: HotkeyStatus::LocalFallback {
                        shortcut: shortcut.to_owned(),
                        reason: format!("Wayland / X11 indisponible : {err}"),
                    },
                }
            }
        };

        service.set_replay_shortcut(shortcut);
        service
    }

    /// Updates the registered replay save hotkey string.
    pub fn set_replay_shortcut(&mut self, shortcut: &str) {
        self.shortcut_label = shortcut.trim().to_owned();

        if let Some(manager) = &self.manager
            && let Some(prev) = self.registered.take()
        {
            let _ = manager.unregister(prev);
        }

        let Some(manager) = &self.manager else {
            self.status = HotkeyStatus::LocalFallback {
                shortcut: self.shortcut_label.clone(),
                reason: "raccourci global restreint (Wayland)".to_owned(),
            };
            return;
        };

        let parsed = HotKey::from_str(&self.shortcut_label).unwrap_or_else(|_| {
            HotKey::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyR)
        });

        match manager.register(parsed) {
            Ok(()) => {
                info!(shortcut = %self.shortcut_label, "registered global replay hotkey");
                self.registered = Some(parsed);
                self.status = HotkeyStatus::GlobalActive(self.shortcut_label.clone());
            }
            Err(err) => {
                warn!(shortcut = %self.shortcut_label, error = %err, "failed to register global hotkey");
                self.status = HotkeyStatus::LocalFallback {
                    shortcut: self.shortcut_label.clone(),
                    reason: format!("enregistrement global refusé : {err}"),
                };
            }
        }
    }

    /// Returns the current hotkey registration status for UI display.
    #[must_use]
    pub const fn status(&self) -> &HotkeyStatus {
        &self.status
    }

    /// Polls both system-wide hotkey events and in-window fallback (`Ctrl+Shift+R`).
    #[must_use]
    pub fn poll_replay_triggered(&self, ctx: &egui::Context) -> bool {
        let mut triggered = false;

        if let Some(hotkey) = self.registered {
            while let Ok(event) = GlobalHotKeyEvent::receiver().try_recv() {
                if event.id == hotkey.id() && event.state == HotKeyState::Pressed {
                    triggered = true;
                }
            }
        }

        if !triggered && !ctx.egui_wants_keyboard_input() {
            let local_pressed =
                ctx.input(|i| i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(egui::Key::R));
            if local_pressed {
                triggered = true;
            }
        }

        triggered
    }
}
