//! Bounded project snapshot Undo/Redo history (`MAX_HISTORY_LEN = 50`).

use std::collections::VecDeque;

use crate::project::StudioProject;

/// Maximum number of undo steps retained in memory.
pub const MAX_HISTORY_LEN: usize = 50;

#[derive(Debug, Clone)]
struct HistoryEntry {
    label: String,
    snapshot: StudioProject,
}

/// Bounded undo/redo stack tracking every reversible [`StudioProject`] mutation.
#[derive(Debug, Default)]
pub struct CommandHistory {
    undo_stack: VecDeque<HistoryEntry>,
    redo_stack: Vec<HistoryEntry>,
}

impl CommandHistory {
    /// Creates an empty history stack.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the `before` project state for an operation named `label`, clearing redo steps.
    pub fn record(&mut self, label: impl Into<String>, before: StudioProject) {
        if self
            .undo_stack
            .back()
            .is_some_and(|last| last.snapshot == before)
        {
            // Avoid pushing duplicate consecutive snapshots when nothing actually changed,
            // though clear redo if a new mutation happened.
            self.redo_stack.clear();
            return;
        }
        if self.undo_stack.len() >= MAX_HISTORY_LEN {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(HistoryEntry {
            label: label.into(),
            snapshot: before,
        });
        self.redo_stack.clear();
    }

    /// Restores the most recent snapshot into `current`, pushing `current` onto redo.
    ///
    /// Returns the undone action label, or `None` when the undo stack is empty.
    pub fn undo(&mut self, current: &mut StudioProject) -> Option<String> {
        let entry = self.undo_stack.pop_back()?;
        let label = entry.label.clone();
        self.redo_stack.push(HistoryEntry {
            label: entry.label,
            snapshot: current.clone(),
        });
        *current = entry.snapshot;
        Some(label)
    }

    /// Re-applies the most recently undone snapshot into `current`.
    ///
    /// Returns the redone action label, or `None` when the redo stack is empty.
    pub fn redo(&mut self, current: &mut StudioProject) -> Option<String> {
        let entry = self.redo_stack.pop()?;
        let label = entry.label.clone();
        if self.undo_stack.len() >= MAX_HISTORY_LEN {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(HistoryEntry {
            label: entry.label,
            snapshot: current.clone(),
        });
        *current = entry.snapshot;
        Some(label)
    }

    /// Returns `true` when at least one undo step is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` when at least one redo step is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Returns the description of the next action that [`Self::undo`] would revert.
    #[must_use]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo_stack.back().map(|e| e.label.as_str())
    }

    /// Returns the description of the next action that [`Self::redo`] would restore.
    #[must_use]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo_stack.last().map(|e| e.label.as_str())
    }

    /// Returns the current number of stored undo snapshots.
    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Clears all undo and redo snapshots.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}
