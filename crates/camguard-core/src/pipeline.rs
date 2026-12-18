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

    fn make_glare_frame() -> PreallocatedFrame {
        let mut frame = PreallocatedFrame::new(64, 64);
        for px in frame.as_mut_slice().chunks_exact_mut(3) {
            px.copy_from_slice(&[70, 65, 60]);
        }
        let data = frame.as_mut_slice();
        for y in 28..36 {
            for x in 28..36 {
                let off = (y * 64 + x) * 3;
                data[off..off + 3].copy_from_slice(&[250, 248, 246]);
            }
        }
        frame
    }

    #[test]
    fn paused_pipeline_is_pure_passthrough() {
        let mut pipeline = DefensePipeline::new();
        let mut frame = make_glare_frame();
        let original = frame.as_slice().to_vec();
        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 1000,
        };
        let rois = DetectionSnapshot::default();
        let cfg = DefenseConfig::default();
        let mut scratch = RoiScratchpad::new(256);

        pipeline.process(&mut frame, &meta, &rois, &cfg, true, &mut scratch);
        assert_eq!(frame.as_slice(), original.as_slice());
    }

    #[test]
    fn disabled_defenses_are_pure_passthrough() {
        let mut pipeline = DefensePipeline::new();
        let mut frame = make_glare_frame();
        let original = frame.as_slice().to_vec();
        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 1000,
        };
        let rois = DetectionSnapshot::default();
        let mut cfg = DefenseConfig::default();
        cfg.reflection.enabled = false;
        cfg.eye_gaze.enabled = false;
        cfg.hands_keyboard.enabled = false;
        cfg.text_pen.enabled = false;
        cfg.lip_reading.enabled = false;
        cfg.screens.enabled = false;
        let mut scratch = RoiScratchpad::new(256);

        pipeline.process(&mut frame, &meta, &rois, &cfg, false, &mut scratch);
        assert_eq!(frame.as_slice(), original.as_slice());
    }

    #[test]
    fn active_reflection_defense_suppresses_glare_in_pipeline() {
        use crate::roi::{NormRect, RoiKind, TrackedRoi};

        let mut pipeline = DefensePipeline::new();
        let mut frame = make_glare_frame();
        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 1000,
        };
        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![TrackedRoi {
                id: 1,
                kind: RoiKind::Glasses,
                rect: NormRect::new(20.0 / 64.0, 20.0 / 64.0, 24.0 / 64.0, 24.0 / 64.0),
                vx: 0.0,
                vy: 0.0,
                confidence: 0.95,
                age_frames: 1,
            }],
        };
        let cfg = DefenseConfig::default();
        let mut scratch = RoiScratchpad::new(256);

        pipeline.process(&mut frame, &meta, &rois, &cfg, false, &mut scratch);

        let center_off = (32 * 64 + 32) * 3;
        let s = frame.as_slice();
        let center_luma =
            (77 * s[center_off] as u32 + 150 * s[center_off + 1] as u32 + 29 * s[center_off + 2] as u32)
                >> 8;
        assert!(center_luma < 140);

        let bg_off = (2 * 64 + 2) * 3;
        assert_eq!(&s[bg_off..bg_off + 3], &[70, 65, 60]);
    }
}
