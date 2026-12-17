use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Pen, Paper & Readable Text Protection module (Phase 3 implementation).
#[derive(Debug, Default)]
pub struct TextPenDefense;

impl DefenseModule for TextPenDefense {
    fn id(&self) -> DefenseId {
        DefenseId::TextPen
    }

    fn apply(
        &mut self,
        _frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        _rois: &DetectionSnapshot,
        _intensity: Intensity,
        _scratch: &mut RoiScratchpad,
    ) {
        // Phase 3: pixelate/blur detected text blocks, paper regions, and pen-tip trajectories.
    }
}
