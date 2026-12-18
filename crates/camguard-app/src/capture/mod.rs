pub mod nokhwa_cam;

use thiserror::Error;

use camguard_core::config::CameraConfig;
use camguard_core::frame::PreallocatedFrame;

pub const AUTO_CAMERA_ID: &str = "auto";

/// Description of an available capture source shown in the UI selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraDescriptor {
    pub id: String,
    pub name: String,
}

/// Errors produced by video capture sources.
#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("no camera detected")]
    NoCamera,

    #[error("camera open error: {0}")]
    Open(String),

    #[error("frame capture error: {0}")]
    Read(String),
}

/// Abstraction over physical webcam video sources.
///
/// Opened and polled exclusively on Thread 1 (`camguard-rt`) so platform backends
/// like Windows MSMF remain affine to their thread.
pub trait VideoSource {
    fn name(&self) -> &str;
    fn resolution(&self) -> (u32, u32);
    fn fps(&self) -> u32;
    fn read_frame_rgb(&mut self, dst: &mut PreallocatedFrame) -> Result<(), CaptureError>;
}

/// Enumerate available physical capture sources.
pub fn enumerate_cameras() -> Vec<CameraDescriptor> {
    let mut list = Vec::new();

    match nokhwa::query(nokhwa::utils::ApiBackend::Auto) {
        Ok(infos) => {
            for info in infos {
                if let nokhwa::utils::CameraIndex::Index(idx) = info.index() {
                    list.push(CameraDescriptor {
                        id: format!("index:{idx}"),
                        name: format!("[{idx}] {}", info.human_name()),
                    });
                }
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed to query physical cameras");
        }
    }

    list
}

/// Open the requested physical camera source, returning an error if none is available.
pub fn open_source(cfg: &CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError> {
    let w = cfg.width.max(320);
    let h = cfg.height.max(240);
    let fps = cfg.fps.clamp(5, 60);

    if cfg.source == AUTO_CAMERA_ID || cfg.source.is_empty() {
        match nokhwa::query(nokhwa::utils::ApiBackend::Auto) {
            Ok(infos) => {
                let first_idx = infos.into_iter().find_map(|info| match info.index() {
                    nokhwa::utils::CameraIndex::Index(i) => Some(*i),
                    _ => None,
                });
                let Some(idx) = first_idx else {
                    return Err(CaptureError::NoCamera);
                };
                let cam = nokhwa_cam::NokhwaCameraSource::open(idx, w, h, fps)?;
                return Ok(Box::new(cam));
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to query physical cameras");
                return nokhwa_cam::NokhwaCameraSource::open(0, w, h, fps)
                    .map(|cam| Box::new(cam) as Box<dyn VideoSource>)
                    .map_err(|_| CaptureError::NoCamera);
            }
        }
    }

    if let Some(rest) = cfg.source.strip_prefix("index:") {
        let index: u32 = rest
            .parse()
            .map_err(|_| CaptureError::Open(format!("invalid camera id '{}'", cfg.source)))?;
        match nokhwa_cam::NokhwaCameraSource::open(index, w, h, fps) {
            Ok(cam) => Ok(Box::new(cam)),
            Err(err) => {
                if enumerate_cameras().is_empty() {
                    Err(CaptureError::NoCamera)
                } else {
                    Err(err)
                }
            }
        }
    } else {
        Err(CaptureError::Open(format!(
            "unknown camera source '{}'",
            cfg.source
        )))
    }
}
