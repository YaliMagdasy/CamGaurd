use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Eye & Gaze Anti-Inference module (Phase 2 implementation).
#[derive(Debug, Default)]
pub struct EyeGazeDefense;

impl DefenseModule for EyeGazeDefense {
    fn id(&self) -> DefenseId {
        DefenseId::EyeGaze
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 2: cornea glare removal + temporal downsampling (5-8 FPS) on eye ROIs.
    }
}
