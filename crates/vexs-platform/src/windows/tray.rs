//! Windows system tray implementation via `tray-icon` running on the main Win32/winit loop.

use std::sync::mpsc::{self, Receiver};

use tracing::info;
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::error::{PlatformError, Result};
use crate::tray::{
    SystemTrayHandle, TrayAction, TrayIconData, TrayWakeupCallback, default_tray_icon_rgba,
};

/// Windows taskbar notification area handle hosted on the active Win32 `eframe` UI thread.
pub struct WindowsSystemTray {
    rx: Receiver<TrayAction>,
    tray: Option<TrayIcon>,
}

impl WindowsSystemTray {
    /// Creates the Windows tray icon and quick context menu (`Afficher/Masquer`, `Replay`, `Quitter`).
    pub fn spawn(icon: Option<TrayIconData>, wakeup: Option<TrayWakeupCallback>) -> Result<Self> {
        let (icon_rgba, icon_w, icon_h) = match icon {
            Some(data)
                if data.width > 0
                    && data.height > 0
                    && data.rgba.len() == (data.width as usize) * (data.height as usize) * 4 =>
            {
                (data.rgba, data.width, data.height)
            }
            _ => {
                let size = 32_u32;
                (default_tray_icon_rgba(size), size, size)
            }
        };

        let icon = Icon::from_rgba(icon_rgba, icon_w, icon_h)
            .map_err(|err| PlatformError::Portal(format!("tray icon RGBA error: {err}")))?;

        let menu = Menu::new();
        let item_toggle = MenuItem::new("Afficher / Masquer", true, None);
        let item_replay = MenuItem::new("Sauvegarder le Replay", true, None);
        let item_quit = MenuItem::new("Quitter VEXS", true, None);

        let id_toggle = item_toggle.id().clone();
        let id_replay = item_replay.id().clone();
        let id_quit = item_quit.id().clone();

        let sep = PredefinedMenuItem::separator();
        menu.append_items(&[&item_toggle, &item_replay, &sep, &item_quit])
            .map_err(|err| PlatformError::Portal(format!("tray menu append error: {err}")))?;

        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("VEXS — Video Engine & eXchange Studio")
            .with_icon(icon)
            .build()
            .map_err(|err| PlatformError::Portal(format!("Windows tray build failed: {err}")))?;

        let (tx_menu, rx) = mpsc::channel();
        let tx_click = tx_menu.clone();
        let wake_menu = wakeup.clone();
        let wake_click = wakeup;

        MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
            let mapped = if event.id == id_toggle {
                Some(TrayAction::ToggleVisibility)
            } else if event.id == id_replay {
                Some(TrayAction::SaveReplay)
            } else if event.id == id_quit {
                Some(TrayAction::Quit)
            } else {
                None
            };
            if let Some(action) = mapped {
                let _ = tx_menu.send(action);
                if let Some(cb) = &wake_menu {
                    cb();
                }
            }
        }));

        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let _ = tx_click.send(TrayAction::ToggleVisibility);
                if let Some(cb) = &wake_click {
                    cb();
                }
            }
        }));

        info!("Windows system tray icon initialized");
        Ok(Self {
            rx,
            tray: Some(tray),
        })
    }
}

impl SystemTrayHandle for WindowsSystemTray {
    fn poll_action(&mut self) -> Option<TrayAction> {
        self.rx.try_recv().ok()
    }

    fn shutdown(&mut self) {
        self.tray.take();
    }
}
