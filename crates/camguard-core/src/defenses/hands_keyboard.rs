use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Hands, Fingers & Keyboard Anti-Inference module (Phase 3 implementation).
#[derive(Debug, Default)]
pub struct HandsKeyboardDefense;

impl DefenseModule for HandsKeyboardDefense {
    fn id(&self) -> DefenseId {
        DefenseId::HandsKeyboard
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 3: localized blur + 300-500ms temporal decimation on hand/keyboard ROIs.
    }
}
