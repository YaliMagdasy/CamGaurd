use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Background Screens & Whiteboards Protection module (Phase 3 implementation).
#[derive(Debug, Default)]
pub struct ScreensDefense;

impl DefenseModule for ScreensDefense {
    fn id(&self) -> DefenseId {
        DefenseId::Screens
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 3: selective blur on background monitors, laptops, phones, and whiteboards.
    }
}
