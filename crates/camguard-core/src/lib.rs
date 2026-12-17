pub mod color;
pub mod config;
pub mod defenses;
pub mod frame;
pub mod pipeline;
pub mod roi;
pub mod telemetry;

use thiserror::Error;

/// Errors returned by `camguard-core` primitives.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid frame dimensions {width}x{height}: {reason}")]
    InvalidDimensions {
        width: usize,
        height: usize,
        reason: &'static str,
    },

    #[error("buffer length mismatch: expected {expected} bytes, got {actual}")]
    BufferLengthMismatch { expected: usize, actual: usize },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("config parse error: {0}")]
    TomlDe(#[from] toml::de::Error),

    #[error("config serialize error: {0}")]
    TomlSer(#[from] toml::ser::Error),
}
