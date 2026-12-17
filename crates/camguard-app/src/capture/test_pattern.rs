use std::time::{Duration, Instant};

use camguard_core::frame::PreallocatedFrame;

use crate::capture::{CaptureError, VideoSource};

/// Paced 30 FPS synthetic SMPTE-style color-bar test pattern with zero per-frame allocations.
pub struct TestPatternSource {
    label: String,
    width: u32,
    height: u32,
    fps: u32,
    base_rgb: Vec<u8>,
    frame_idx: u64,
    interval: Duration,
    next_deadline: Instant,
}

impl TestPatternSource {
    pub fn new(width: u32, height: u32, fps: u32) -> Self {
        let fps = fps.max(1);
        let w = width as usize;
        let h = height as usize;
        let mut base_rgb = vec![0u8; w * h * 3];

        // 8 classic SMPTE-inspired color bars across the top 75% and dark slate bands below.
        const BARS: [[u8; 3]; 8] = [
            [215, 215, 215], // Silver/White
            [215, 215, 24],  // Yellow
            [24, 215, 215],  // Cyan
            [24, 215, 24],   // Green
            [215, 24, 215],  // Magenta
            [215, 24, 24],   // Red
            [24, 24, 215],   // Blue
            [18, 22, 30],    // Dark Slate
        ];

        let top_h = (h * 3) / 4;
        for y in 0..h {
            let row = &mut base_rgb[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                let rgb = if y < top_h {
                    let bar = (x * BARS.len()) / w;
                    BARS[bar.min(BARS.len() - 1)]
                } else {
                    let shade = 22 + (((x * 48) / w) as u8);
                    [shade, shade + 4, shade + 10]
                };
                let off = x * 3;
                row[off] = rgb[0];
                row[off + 1] = rgb[1];
                row[off + 2] = rgb[2];
            }
        }

        let interval = Duration::from_secs_f64(1.0 / fps as f64);
        Self {
            label: format!("Test Pattern ({width}x{height})"),
            width,
            height,
            fps,
            base_rgb,
            frame_idx: 0,
            interval,
            next_deadline: Instant::now() + interval,
        }
    }

    fn draw_motion_overlay(&self, dst: &mut [u8]) {
        let w = self.width as usize;
        let h = self.height as usize;
        if w < 32 || h < 32 {
            return;
        }

        // Moving emerald/white scan bar in the lower 25% band.
        let band_y0 = (h * 3) / 4 + (h / 16);
        let band_y1 = (band_y0 + (h / 16).max(8)).min(h);
        let bar_w = (w / 10).max(16);
        let span = w.saturating_sub(bar_w).max(1);
        let bar_x0 = ((self.frame_idx as usize) * 10) % span;
        let bar_x1 = (bar_x0 + bar_w).min(w);

        for y in band_y0..band_y1 {
            let row = &mut dst[y * w * 3..(y + 1) * w * 3];
            for x in bar_x0..bar_x1 {
                let off = x * 3;
                row[off] = 16;
                row[off + 1] = 185;
                row[off + 2] = 129;
            }
        }

        // Pulsing corner heartbeat square (top-left).
        let pulse = if (self.frame_idx / 15).is_multiple_of(2) {
            [16u8, 185, 129]
        } else {
            [245u8, 158, 11]
        };
        let box_sz = (h / 24).clamp(6, 28);
        for y in 8..(8 + box_sz).min(h) {
            let row = &mut dst[y * w * 3..(y + 1) * w * 3];
            for x in 8..(8 + box_sz).min(w) {
                let off = x * 3;
                row[off] = pulse[0];
                row[off + 1] = pulse[1];
                row[off + 2] = pulse[2];
            }
        }
    }
}

impl VideoSource for TestPatternSource {
    fn name(&self) -> &str {
        &self.label
    }

    fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn fps(&self) -> u32 {
        self.fps
    }

    fn read_frame_rgb(&mut self, dst: &mut PreallocatedFrame) -> Result<(), CaptureError> {
        let now = Instant::now();
        if self.next_deadline > now {
            std::thread::sleep(self.next_deadline - now);
        }
        self.next_deadline += self.interval;
        // Clamp drift if the thread stalled for more than two frame intervals.
        let now_after = Instant::now();
        if now_after > self.next_deadline + self.interval * 2 {
            self.next_deadline = now_after + self.interval;
        }

        dst.ensure_size(self.width, self.height);
        let slice = dst.as_mut_slice();
        slice.copy_from_slice(&self.base_rgb);
        self.draw_motion_overlay(slice);
        self.frame_idx = self.frame_idx.wrapping_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_produces_distinct_paced_frames() {
        let mut src = TestPatternSource::new(64, 48, 60);
        let mut f1 = PreallocatedFrame::new(64, 48);
        let mut f2 = PreallocatedFrame::new(64, 48);

        src.read_frame_rgb(&mut f1).unwrap();
        src.read_frame_rgb(&mut f2).unwrap();

        assert_eq!(f1.as_slice().len(), 64 * 48 * 3);
        assert_eq!(f2.as_slice().len(), 64 * 48 * 3);
        assert_ne!(f1.as_slice(), f2.as_slice());
    }
}
