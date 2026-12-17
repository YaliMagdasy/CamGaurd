use crate::config::DefenseConfig;
use crate::defenses::eye_gaze::EyeGazeDefense;
use crate::defenses::hands_keyboard::HandsKeyboardDefense;
use crate::defenses::lip_reading::LipReadingDefense;
use crate::defenses::reflection::ReflectionDefense;
use crate::defenses::screens::ScreensDefense;
use crate::defenses::text_pen::TextPenDefense;
use crate::defenses::DefenseModule;
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::DetectionSnapshot;

/// Ordered modular processing pipeline executed on Thread 1.
pub struct DefensePipeline {
    modules: Vec<Box<dyn DefenseModule>>,
}

impl Default for DefensePipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl DefensePipeline {
    pub fn new() -> Self {
        Self {
            modules: vec![
                Box::new(ReflectionDefense),
                Box::new(EyeGazeDefense),
                Box::new(HandsKeyboardDefense),
                Box::new(TextPenDefense),
                Box::new(LipReadingDefense),
                Box::new(ScreensDefense),
            ],
        }
    }

    /// Apply enabled defense modules in order, or immediately passthrough when `paused` is true.
    pub fn process(
        &mut self,
        frame: &mut PreallocatedFrame,
        meta: &FrameMeta,
        rois: &DetectionSnapshot,
        config: &DefenseConfig,
        paused: bool,
        scratch: &mut RoiScratchpad,
    ) {
        if paused {
            return;
        }
        for module in &mut self.modules {
            let setting = config.get(module.id());
            if setting.enabled {
                module.apply(frame, meta, rois, setting.intensity, scratch);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase1_pipeline_is_pure_passthrough_paused_and_active() {
        let mut pipeline = DefensePipeline::new();
        let mut frame = PreallocatedFrame::new(8, 8);
        for (i, b) in frame.as_mut_slice().iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let original = frame.as_slice().to_vec();
        let meta = FrameMeta {
            width: 8,
            height: 8,
            sequence: 1,
            timestamp_ns: 1000,
        };
        let rois = DetectionSnapshot::default();
        let cfg = DefenseConfig::default();
        let mut scratch = RoiScratchpad::new(256);

        pipeline.process(&mut frame, &meta, &rois, &cfg, true, &mut scratch);
        assert_eq!(frame.as_slice(), original.as_slice());

        pipeline.process(&mut frame, &meta, &rois, &cfg, false, &mut scratch);
        assert_eq!(frame.as_slice(), original.as_slice());
    }
}
