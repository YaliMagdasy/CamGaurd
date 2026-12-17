pub mod nokhwa_cam;
pub mod test_pattern;

use thiserror::Error;

use camguard_core::config::CameraConfig;
use camguard_core::frame::PreallocatedFrame;

pub const TEST_PATTERN_ID: &str = "test_pattern";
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
    #[error("camera open error: {0}")]
    Open(String),

    #[error("frame capture error: {0}")]
    Read(String),
}

/// Abstraction over physical webcams and the synthetic 720p test pattern.
///
/// Opened and polled exclusively on Thread 1 (`camguard-rt`) so platform backends
/// like Windows MSMF remain affine to their thread.
pub trait VideoSource {
    fn name(&self) -> &str;
    fn resolution(&self) -> (u32, u32);
    fn fps(&self) -> u32;
    fn read_frame_rgb(&mut self, dst: &mut PreallocatedFrame) -> Result<(), CaptureError>;
}

/// Enumerate available capture sources, always placing the synthetic test pattern first.
pub fn enumerate_cameras() -> Vec<CameraDescriptor> {
    let mut list = vec![CameraDescriptor {
        id: TEST_PATTERN_ID.to_owned(),
        name: "Test Pattern (Synthetic 720p)".to_owned(),
    }];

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

/// Open the requested video source, falling back cleanly to the synthetic test pattern if unavailable.
pub fn open_source(
    cfg: &CameraConfig,
    force_test_pattern: bool,
) -> (Box<dyn VideoSource>, Option<String>) {
    let w = cfg.width.max(320);
    let h = cfg.height.max(240);
    let fps = cfg.fps.clamp(5, 60);

    if force_test_pattern || cfg.source == TEST_PATTERN_ID {
        return (
            Box::new(test_pattern::TestPatternSource::new(w, h, fps)),
            None,
        );
    }

    let index = if cfg.source == AUTO_CAMERA_ID {
        0
    } else if let Some(rest) = cfg.source.strip_prefix("index:") {
        match rest.parse::<u32>() {
            Ok(i) => i,
            Err(_) => {
                let msg = format!(
                    "Invalid camera id '{}'; using synthetic test pattern",
                    cfg.source
                );
                return (
                    Box::new(test_pattern::TestPatternSource::new(w, h, fps)),
                    Some(msg),
                );
            }
        }
    } else {
        0
    };

    match nokhwa_cam::NokhwaCameraSource::open(index, w, h, fps) {
        Ok(cam) => (Box::new(cam), None),
        Err(err) => {
            let msg = format!("No physical camera available ({err}); using synthetic test pattern");
            tracing::warn!("{msg}");
            (
                Box::new(test_pattern::TestPatternSource::new(w, h, fps)),
                Some(msg),
            )
        }
    }
}
