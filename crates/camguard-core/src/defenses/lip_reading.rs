use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Silent Lip-Reading Defense module (Phase 2 implementation).
#[derive(Debug, Default)]
pub struct LipReadingDefense;

impl DefenseModule for LipReadingDefense {
    fn id(&self) -> DefenseId {
        DefenseId::LipReading
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 2: mouth ROI temporal decimation (3-5 FPS) + localized motion blur.
    }
}
