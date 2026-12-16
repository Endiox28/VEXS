//! Declarative scene automation macros & non-blocking step sequences.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::id::{MacroId, SceneId, SourceId};

/// Event or shortcut that triggers execution of a [`MacroSequence`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MacroTrigger {
    /// Triggered by a keyboard shortcut inside the app (e.g. `"Ctrl+1"`, `"F9"`).
    ManualHotkey {
        /// Shortcut combination string.
        #[serde(default)]
        shortcut: String,
    },
    /// Automatically triggered when switching to `scene_id`.
    OnSceneEnter {
        /// Target scene identifier.
        scene_id: SceneId,
    },
    /// Automatically triggered when leaving `scene_id`.
    OnSceneLeave {
        /// Departed scene identifier.
        scene_id: SceneId,
    },
}

impl Default for MacroTrigger {
    fn default() -> Self {
        Self::ManualHotkey {
            shortcut: "Ctrl+1".to_owned(),
        }
    }
}

/// Single step inside an asynchronous [`MacroSequence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MacroAction {
    /// Switches the active/program scene.
    SwitchScene {
        /// Destination scene ID.
        scene_id: SceneId,
    },
    /// Shows or hides a specific source inside `scene_id`.
    SetSourceVisibility {
        /// Parent scene ID.
        scene_id: SceneId,
        /// Target source item ID.
        source_id: SourceId,
        /// Desired visibility state.
        visible: bool,
    },
    /// Enables/disables or updates intensity on a source filter by index.
    SetFilterParam {
        /// Parent scene ID.
        scene_id: SceneId,
        /// Target source item ID.
        source_id: SourceId,
        /// Zero-based index into `SceneItem::filters`.
        filter_index: usize,
        /// Optional new enabled flag (`None` keeps existing state).
        #[serde(default)]
        enabled: Option<bool>,
        /// Optional new intensity/value parameter (`None` keeps existing state).
        #[serde(default)]
        intensity: Option<f32>,
    },
    /// Saves the active RAM Replay Buffer snapshot immediately to disk.
    TriggerReplaySave,
    /// Non-blocking delay before executing the next step in the sequence.
    DelayMs {
        /// Delay duration in milliseconds.
        duration_ms: u64,
    },
}

impl MacroAction {
    /// Human-readable label for UI editing.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::SwitchScene { .. } => "Changer de scène",
            Self::SetSourceVisibility { .. } => "Visibilité source",
            Self::SetFilterParam { .. } => "Paramètre filtre",
            Self::TriggerReplaySave => "Sauvegarder Replay",
            Self::DelayMs { .. } => "Pause (ms)",
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Ordered sequence of non-blocking actions triggered automatically or via shortcut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MacroSequence {
    /// Unique identifier for this macro.
    pub id: MacroId,
    /// Display name shown in the Macros editor.
    pub name: String,
    /// Whether trigger dispatch is enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Event or shortcut that starts this sequence.
    pub trigger: MacroTrigger,
    /// Ordered list of steps executed asynchronously.
    pub actions: Vec<MacroAction>,
}

impl Default for MacroSequence {
    fn default() -> Self {
        Self::new("Nouvelle Macro")
    }
}

impl MacroSequence {
    /// Creates an enabled macro sequence with a default manual hotkey trigger.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: MacroId::new(),
            name: name.into(),
            enabled: true,
            trigger: MacroTrigger::default(),
            actions: vec![MacroAction::TriggerReplaySave],
        }
    }

    /// Validates finite numeric parameters inside this macro.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CoreError::InvalidConfig(
                "macro sequence name cannot be empty".to_owned(),
            ));
        }
        for action in &self.actions {
            if let MacroAction::SetFilterParam {
                intensity: Some(val),
                ..
            } = action
                && !val.is_finite()
            {
                return Err(CoreError::InvalidConfig(format!(
                    "macro filter intensity must be finite, got {val}"
                )));
            }
        }
        Ok(())
    }
}
