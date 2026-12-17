/// Normalized `[0.0, 1.0]` axis-aligned bounding box in frame coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NormRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl NormRect {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        let x = x.clamp(0.0, 1.0);
        let y = y.clamp(0.0, 1.0);
        let w = w.clamp(0.0, 1.0 - x);
        let h = h.clamp(0.0, 1.0 - y);
        Self { x, y, w, h }
    }

    /// Convert normalized coordinates to clamped pixel `(x, y, width, height)`.
    pub fn to_pixel_rect(self, frame_w: u32, frame_h: u32) -> (u32, u32, u32, u32) {
        if frame_w == 0 || frame_h == 0 {
            return (0, 0, 0, 0);
        }
        let px = ((self.x * frame_w as f32).round() as i64).clamp(0, frame_w as i64) as u32;
        let py = ((self.y * frame_h as f32).round() as i64).clamp(0, frame_h as i64) as u32;
        let max_w = frame_w.saturating_sub(px);
        let max_h = frame_h.saturating_sub(py);
        let pw = ((self.w * frame_w as f32).round() as i64).clamp(0, max_w as i64) as u32;
        let ph = ((self.h * frame_h as f32).round() as i64).clamp(0, max_h as i64) as u32;
        (px, py, pw, ph)
    }
}

/// Semantic region classes produced by Thread 2 ML inference in Phases 2-3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoiKind {
    Glasses,
    LeftEye,
    RightEye,
    Mouth,
    Hand,
    Keyboard,
    PenTip,
    TextBlock,
    Screen,
    Whiteboard,
}

/// Tracked ROI with linear velocity for inter-frame smoothing between ML updates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackedRoi {
    pub id: u32,
    pub kind: RoiKind,
    pub rect: NormRect,
    pub vx: f32,
    pub vy: f32,
    pub confidence: f32,
    pub age_frames: u32,
}

/// Immutable snapshot published by Thread 2 for Thread 1 to consume lock-free.
#[derive(Debug, Clone, Default)]
pub struct DetectionSnapshot {
    pub sequence: u64,
    pub rois: Vec<TrackedRoi>,
}

/// Lightweight EMA + linear extrapolation helper for smooth ROI tracking between ML frames.
#[derive(Debug, Clone, Copy)]
pub struct RoiSmoother {
    pub alpha: f32,
}

impl Default for RoiSmoother {
    fn default() -> Self {
        Self { alpha: 0.45 }
    }
}

impl RoiSmoother {
    pub fn extrapolate(&self, roi: &TrackedRoi, dt_frames: f32) -> NormRect {
        let dt = dt_frames.clamp(0.0, 8.0);
        NormRect::new(
            roi.rect.x + roi.vx * dt,
            roi.rect.y + roi.vy * dt,
            roi.rect.w,
            roi.rect.h,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_rect_clamps_to_frame_bounds() {
        let r = NormRect::new(0.8, 0.75, 0.5, 0.5);
        let (x, y, w, h) = r.to_pixel_rect(1280, 720);
        assert_eq!(x, 1024);
        assert_eq!(y, 540);
        assert_eq!(x + w, 1280);
        assert_eq!(y + h, 720);
    }

    #[test]
    fn smoother_extrapolates_and_clamps() {
        let smoother = RoiSmoother::default();
        let roi = TrackedRoi {
            id: 1,
            kind: RoiKind::Hand,
            rect: NormRect::new(0.2, 0.3, 0.1, 0.1),
            vx: 0.02,
            vy: -0.01,
            confidence: 0.9,
            age_frames: 3,
        };
        let next = smoother.extrapolate(&roi, 2.0);
        assert!((next.x - 0.24).abs() < 1e-6);
        assert!((next.y - 0.28).abs() < 1e-6);
    }
}
