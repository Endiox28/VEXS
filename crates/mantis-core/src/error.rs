//! Error types for `mantis-core`.

use std::path::PathBuf;

use thiserror::Error;

use crate::id::{SceneId, SourceId};

/// Result type alias using [`CoreError`].
pub type Result<T> = std::result::Result<T, CoreError>;

/// Errors produced by core project validation, scene operations, and configuration I/O.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Underlying filesystem I/O error.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// File path involved in the failed operation.
        path: PathBuf,
        /// Source I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to serialize a project to TOML.
    #[error("TOML serialization error: {0}")]
    TomlSerialize(#[from] toml::ser::Error),

    /// Failed to deserialize a project from TOML.
    #[error("TOML deserialization error: {0}")]
    TomlDeserialize(#[from] toml::de::Error),

    /// Referenced scene ID does not exist in the project.
    #[error("scene not found: {0}")]
    SceneNotFound(SceneId),

    /// Referenced source item ID does not exist in the scene.
    #[error("source item not found: {0}")]
    SourceNotFound(SourceId),

    /// Attempted to remove the last remaining scene in a project.
    #[error("cannot remove the last remaining scene ({0})")]
    CannotRemoveLastScene(SceneId),

    /// Duplicate identifier encountered during validation.
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),

    /// Invalid canvas dimensions or framerate.
    #[error("invalid canvas configuration: {0}")]
    InvalidCanvas(String),

    /// Invalid 2D transform or crop parameters.
    #[error("invalid transform: {0}")]
    InvalidTransform(String),

    /// Invalid project schema or configuration value.
    #[error("invalid project configuration: {0}")]
    InvalidConfig(String),
}
