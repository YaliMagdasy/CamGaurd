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
                Box::new(LipReadingDefense::default()),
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
            for module in &mut self.modules {
                module.reset();
            }
            return;
        }
        for module in &mut self.modules {
            let setting = config.get(module.id());
            if setting.enabled {
                module.apply(frame, meta, rois, setting.intensity, scratch);
            } else {
                module.reset();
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

    #[test]
    fn active_lip_reading_defense_blurs_speaking_mouth_and_resets_on_pause() {
        use crate::roi::{NormRect, RoiKind, TrackedRoi};

        let mut pipeline = DefensePipeline::new();
        let mut cfg = DefenseConfig::default();
        cfg.reflection.enabled = false;
        cfg.eye_gaze.enabled = false;
        cfg.hands_keyboard.enabled = false;
        cfg.text_pen.enabled = false;
        cfg.screens.enabled = false;
        cfg.lip_reading.enabled = true;

        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![TrackedRoi {
                id: 4,
                kind: RoiKind::Mouth,
                rect: NormRect::new(32.0 / 128.0, 48.0 / 128.0, 64.0 / 128.0, 32.0 / 128.0),
                vx: 0.0,
                vy: 0.0,
                confidence: 0.95,
                age_frames: 1,
            }],
        };
        let mut scratch = RoiScratchpad::new(256);

        let make_closed = || {
            let mut f = PreallocatedFrame::new(128, 128);
            for px in f.as_mut_slice().chunks_exact_mut(3) {
                px.copy_from_slice(&[160, 120, 100]);
            }
            for y in 62..65 {
                for x in 38..90 {
                    let off = (y * 128 + x) * 3;
                    f.as_mut_slice()[off..off + 3].copy_from_slice(&[60, 30, 30]);
                }
            }
            f
        };
        let make_talking = || {
            let mut f = PreallocatedFrame::new(128, 128);
            for px in f.as_mut_slice().chunks_exact_mut(3) {
                px.copy_from_slice(&[160, 120, 100]);
            }
            // Open mouth dark cavity + upper white teeth band (4px-wide stripes for macro contrast).
            for y in 52..76 {
                for x in 36..92 {
                    let rgb = if y < 60 && (x / 4) % 2 == 0 {
                        [235, 230, 225]
                    } else {
                        [25, 15, 20]
                    };
                    let off = (y * 128 + x) * 3;
                    f.as_mut_slice()[off..off + 3].copy_from_slice(&rgb);
                }
            }
            f
        };
        let mouth_contrast = |f: &PreallocatedFrame| -> u32 {
            let s = f.as_slice();
            let mut total = 0u32;
            for y in 56..72 {
                for x in 44..84 {
                    let a = s[(y * 128 + x) * 3] as i32;
                    let b = s[(y * 128 + x + 1) * 3] as i32;
                    total += (a - b).unsigned_abs();
                }
            }
            total
        };

        // Frame 1 (t=0ms): static baseline is untouched.
        let mut f1 = make_closed();
        let f1_before = f1.as_slice().to_vec();
        let m1 = FrameMeta {
            width: 128,
            height: 128,
            sequence: 1,
            timestamp_ns: 0,
        };
        pipeline.process(&mut f1, &m1, &rois, &cfg, false, &mut scratch);
        assert_eq!(f1.as_slice(), f1_before.as_slice());

        // Frame 2 (t=100ms): mouth opens -> triggers blur pulse reducing mouth contrast.
        let raw_talk = make_talking();
        let raw_c = mouth_contrast(&raw_talk);
        let mut f2 = make_talking();
        let m2 = FrameMeta {
            width: 128,
            height: 128,
            sequence: 2,
            timestamp_ns: 100_000_000,
        };
        pipeline.process(&mut f2, &m2, &rois, &cfg, false, &mut scratch);
        assert!(mouth_contrast(&f2) < raw_c);

        // Pausing passes raw unblurred pixels and resets tracked state.
        let mut f3 = make_talking();
        let f3_before = f3.as_slice().to_vec();
        let m3 = FrameMeta {
            width: 128,
            height: 128,
            sequence: 3,
            timestamp_ns: 133_000_000,
        };
        pipeline.process(&mut f3, &m3, &rois, &cfg, true, &mut scratch);
        assert_eq!(f3.as_slice(), f3_before.as_slice());

        // Resuming on static talking frame establishes fresh baseline -> untouched.
        let mut f4 = make_talking();
        let f4_before = f4.as_slice().to_vec();
        let m4 = FrameMeta {
            width: 128,
            height: 128,
            sequence: 4,
            timestamp_ns: 166_000_000,
        };
        pipeline.process(&mut f4, &m4, &rois, &cfg, false, &mut scratch);
        assert_eq!(f4.as_slice(), f4_before.as_slice());
    }
}
