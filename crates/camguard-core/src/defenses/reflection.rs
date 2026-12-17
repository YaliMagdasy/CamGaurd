use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Reflection Suppression module (Phase 2 implementation).
#[derive(Debug, Default)]
pub struct ReflectionDefense;

impl DefenseModule for ReflectionDefense {
    fn id(&self) -> DefenseId {
        DefenseId::Reflection
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 2: glasses/specular glare clamping & directional inpainting.
    }
}
