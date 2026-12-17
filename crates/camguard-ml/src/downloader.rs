use std::path::{Path, PathBuf};

use crate::MlError;

/// Ensure quantized ONNX models exist under `dir` (implemented in Phase 2).
pub fn ensure_models_present(_dir: &Path) -> Result<Vec<PathBuf>, MlError> {
    Err(MlError::NotImplemented("model downloader arrives in Phase 2"))
}
