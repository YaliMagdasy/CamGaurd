pub mod eye_gaze;
pub mod hands_keyboard;
pub mod lip_reading;
pub mod reflection;
pub mod screens;
pub mod text_pen;

use crate::config::Intensity;
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Identifiers for the six independent anti-side-channel defense modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DefenseId {
    Reflection,
    EyeGaze,
    HandsKeyboard,
    TextPen,
    LipReading,
    Screens,
}

impl DefenseId {
    pub const ALL: [DefenseId; 6] = [
        DefenseId::Reflection,
        DefenseId::Screens,
        DefenseId::TextPen,
        DefenseId::HandsKeyboard,
        DefenseId::LipReading,
        DefenseId::EyeGaze,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DefenseId::Reflection => "Reflection Suppression",
            DefenseId::EyeGaze => "Eye & Gaze Anti-Inference",
            DefenseId::HandsKeyboard => "Hands & Keyboard Protection",
            DefenseId::TextPen => "Pen, Paper & Text Masking",
            DefenseId::LipReading => "Silent Lip-Reading Defense",
            DefenseId::Screens => "Background Screens & Whiteboards",
        }
    }

    pub fn phase_tag(self) -> &'static str {
        match self {
            DefenseId::Reflection | DefenseId::EyeGaze | DefenseId::LipReading => "Phase 2",
            DefenseId::HandsKeyboard | DefenseId::TextPen | DefenseId::Screens => "Phase 3",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            DefenseId::Reflection => {
                "Clamp and blur specular glare inside glasses & reflective surfaces."
            }
            DefenseId::EyeGaze => {
                "Decimate iris/cornea updates to mask micro-saccades and gaze targets."
            }
            DefenseId::HandsKeyboard => {
                "Blur and temporally decimate hands & keyboards to break keystroke timing."
            }
            DefenseId::TextPen => {
                "Mask detected text blocks, paper sheets, and pen-tip motion."
            }
            DefenseId::LipReading => {
                "Apply brief, periodic mouth blur when talking to disrupt silent lip-reading."
            }
            DefenseId::Screens => {
                "Selectively blur background monitors, laptops, phones, and whiteboards."
            }
        }
    }
}

/// Trait implemented by every modular privacy countermeasure.
pub trait DefenseModule: Send {
    fn id(&self) -> DefenseId;

    fn is_implemented(&self) -> bool {
        false
    }

    /// Reset any internal temporal state (called when paused or disabled).
    fn reset(&mut self) {}

    fn apply(
        &mut self,
        frame: &mut PreallocatedFrame,
        meta: &FrameMeta,
        rois: &DetectionSnapshot,
        intensity: Intensity,
        scratch: &mut RoiScratchpad,
    );
}
