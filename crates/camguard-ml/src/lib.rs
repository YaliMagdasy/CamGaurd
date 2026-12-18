pub mod catalog;
pub mod downloader;
pub mod onnx_shape;
pub mod worker;
pub mod yunet;

use thiserror::Error;

/// Errors returned by the ML catalog, downloader, or inference worker.
#[derive(Debug, Error)]
pub enum MlError {
    #[error("not yet implemented: {0}")]
    NotImplemented(&'static str),

    #[error("model download failed: {0}")]
    Download(String),

    #[error("ONNX runtime error: {0}")]
    Runtime(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
