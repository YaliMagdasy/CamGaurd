use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::{DetectionSnapshot, RoiKind};

const THUMB_W: usize = 16;
const THUMB_H: usize = 8;
const THUMB_LEN: usize = THUMB_W * THUMB_H;
const FALLBACK_FRAME_NS: u64 = 33_333_333;
const ROI_DEADZONE_PX: f32 = 3.0;
const DET_DEADZONE_PX: f32 = 3.5;
const ROI_EMA_ALPHA: f32 = 0.35;

#[derive(Debug, Clone, Copy)]
struct LipReadingParams {
    motion_thresh: f32,
    fade_in_ns: u64,
    pulse_total_ns: u64,
    fade_out_ns: u64,
    cooldown_ns: u64,
    pad_x_frac: f32,
    pad_y_top_frac: f32,
    pad_y_bottom_frac: f32,
    inner_r: f32,
    blur_passes: usize,
    blur_frac: f32,
    blur_min_radius: usize,
    blur_max_radius: usize,
    max_blur_blend: f32,
}

impl LipReadingParams {
    fn from_intensity(intensity: Intensity) -> Self {
        match intensity {
            Intensity::Low => Self {
                motion_thresh: 6.5,
                fade_in_ns: 80_000_000,
                pulse_total_ns: 320_000_000,
                fade_out_ns: 100_000_000,
                cooldown_ns: 480_000_000,
                pad_x_frac: 0.08,
                pad_y_top_frac: 0.08,
                pad_y_bottom_frac: 0.14,
                inner_r: 0.55,
                blur_passes: 1,
                blur_frac: 0.045,
                blur_min_radius: 2,
                blur_max_radius: 5,
                max_blur_blend: 0.78,
            },
            Intensity::Medium => Self {
                motion_thresh: 4.5,
                fade_in_ns: 70_000_000,
                pulse_total_ns: 420_000_000,
                fade_out_ns: 100_000_000,
                cooldown_ns: 320_000_000,
                pad_x_frac: 0.12,
                pad_y_top_frac: 0.12,
                pad_y_bottom_frac: 0.22,
                inner_r: 0.65,
                blur_passes: 2,
                blur_frac: 0.065,
                blur_min_radius: 3,
                blur_max_radius: 8,
                max_blur_blend: 0.90,
            },
            Intensity::High => Self {
                motion_thresh: 3.0,
                fade_in_ns: 60_000_000,
                pulse_total_ns: 550_000_000,
                fade_out_ns: 100_000_000,
                cooldown_ns: 180_000_000,
                pad_x_frac: 0.16,
                pad_y_top_frac: 0.16,
                pad_y_bottom_frac: 0.30,
                inner_r: 0.74,
                blur_passes: 3,
                blur_frac: 0.095,
                blur_min_radius: 4,
                blur_max_radius: 12,
                max_blur_blend: 1.0,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PulseState {
    Idle,
    Pulsing { start_ns: u64, start_seq: u64 },
    Cooldown { start_ns: u64, start_seq: u64 },
}

#[derive(Debug, Clone)]
struct MouthTrack {
    roi_id: u32,
    smooth_cx: f32,
    smooth_cy: f32,
    smooth_w: f32,
    smooth_h: f32,
    det_cx: f32,
    det_cy: f32,
    det_w: f32,
    det_h: f32,
    baseline_thumb: [f32; THUMB_LEN],
    motion_ema: f32,
    last_update_ns: u64,
    last_update_seq: u64,
    pulse_state: PulseState,
    seen_this_frame: bool,
}

/// Silent Lip-Reading Defense module using jitter- and lighting-immune mouth-motion
/// detection gated to brief, periodic in-place feathered blur pulses while talking.
#[derive(Debug, Default)]
pub struct LipReadingDefense {
    tracks: Vec<MouthTrack>,
    last_frame_dims: (u32, u32),
    last_timestamp_ns: u64,
}

impl LipReadingDefense {
    pub fn new() -> Self {
        Self::default()
    }
}

impl DefenseModule for LipReadingDefense {
    fn id(&self) -> DefenseId {
        DefenseId::LipReading
    }

    fn is_implemented(&self) -> bool {
        true
    }

    fn reset(&mut self) {
        self.tracks.clear();
        self.last_frame_dims = (0, 0);
        self.last_timestamp_ns = 0;
    }

    fn apply(
        &mut self,
        frame: &mut PreallocatedFrame,
        meta: &FrameMeta,
        rois: &DetectionSnapshot,
        intensity: Intensity,
        scratch: &mut RoiScratchpad,
    ) {
        let w = frame.width();
        let h = frame.height();
        if w < 4 || h < 4 || frame.as_slice().len() != (w as usize) * (h as usize) * 3 {
            return;
        }

        if (w, h) != self.last_frame_dims || meta.timestamp_ns < self.last_timestamp_ns {
            self.tracks.clear();
        }
        self.last_frame_dims = (w, h);
        self.last_timestamp_ns = meta.timestamp_ns;

        if !rois.rois.iter().any(|r| r.kind == RoiKind::Mouth) {
            self.tracks.clear();
            return;
        }

        for track in &mut self.tracks {
            track.seen_this_frame = false;
        }

        let params = LipReadingParams::from_intensity(intensity);

        for roi in &rois.rois {
            if roi.kind != RoiKind::Mouth {
                continue;
            }

            let (px, py, pw, ph) = roi.rect.to_pixel_rect(w, h);
            if pw < 4 || ph < 4 {
                continue;
            }

            let pad_x = ((pw as f32) * params.pad_x_frac).round() as u32;
            let pad_y_top = ((ph as f32) * params.pad_y_top_frac).round() as u32;
            let pad_y_bottom = ((ph as f32) * params.pad_y_bottom_frac).round() as u32;

            let rx = px.saturating_sub(pad_x);
            let ry = py.saturating_sub(pad_y_top);
            let rx_end = (px + pw).saturating_add(pad_x).min(w);
            let ry_end = (py + ph).saturating_add(pad_y_bottom).min(h);
            let rw = rx_end.saturating_sub(rx);
            let rh = ry_end.saturating_sub(ry);
            if rw < 4 || rh < 4 {
                continue;
            }

            let target_cx = rx as f32 + rw as f32 * 0.5;
            let target_cy = ry as f32 + rh as f32 * 0.5;
            let target_w = rw as f32;
            let target_h = rh as f32;

            let raw_det_cx = px as f32 + pw as f32 * 0.5;
            let raw_det_cy = py as f32 + ph as f32 * 0.5;
            let raw_det_w = pw as f32;
            let raw_det_h = ph as f32;

            let matched_idx =
                find_matching_track(&self.tracks, target_cx, target_cy, target_w, target_h);

            let track_idx = if let Some(idx) = matched_idx {
                let track = &mut self.tracks[idx];
                track.seen_this_frame = true;
                track.roi_id = roi.id;

                // Deadzoned EMA smoothing keeps the blur oval rock-steady despite YuNet jitter.
                if (target_cx - track.smooth_cx).abs() > ROI_DEADZONE_PX {
                    track.smooth_cx += (target_cx - track.smooth_cx) * ROI_EMA_ALPHA;
                }
                if (target_cy - track.smooth_cy).abs() > ROI_DEADZONE_PX {
                    track.smooth_cy += (target_cy - track.smooth_cy) * ROI_EMA_ALPHA;
                }
                track.smooth_w += (target_w - track.smooth_w) * ROI_EMA_ALPHA;
                track.smooth_h += (target_h - track.smooth_h) * ROI_EMA_ALPHA;

                // Deadzone the detection box used for motion sampling so +/-3px box jitter samples identical pixels.
                if (raw_det_cx - track.det_cx).abs() > DET_DEADZONE_PX {
                    track.det_cx += (raw_det_cx - track.det_cx) * ROI_EMA_ALPHA;
                }
                if (raw_det_cy - track.det_cy).abs() > DET_DEADZONE_PX {
                    track.det_cy += (raw_det_cy - track.det_cy) * ROI_EMA_ALPHA;
                }
                if (raw_det_w - track.det_w).abs() > DET_DEADZONE_PX {
                    track.det_w += (raw_det_w - track.det_w) * ROI_EMA_ALPHA;
                }
                if (raw_det_h - track.det_h).abs() > DET_DEADZONE_PX {
                    track.det_h += (raw_det_h - track.det_h) * ROI_EMA_ALPHA;
                }

                let (spx, spy, spw, sph) =
                    smoothed_rect(track.det_cx, track.det_cy, track.det_w, track.det_h, w, h)
                        .unwrap_or((px, py, pw, ph));
                let curr_thumb = extract_mouth_thumb(frame.as_slice(), w, spx, spy, spw, sph);

                let aligned_mad = shift_aligned_mad(&curr_thumb, &track.baseline_thumb);
                track.motion_ema = track.motion_ema * 0.55 + aligned_mad * 0.45;

                let dt_ns = elapsed_ns(
                    track.last_update_ns,
                    track.last_update_seq,
                    meta.timestamp_ns,
                    meta.sequence,
                );
                let dt_sec = dt_ns as f32 * 1e-9;
                let base_alpha = (1.0 - (-dt_sec / 0.22).exp()).clamp(0.05, 0.50);
                let inv_alpha = 1.0 - base_alpha;
                for (b, &c) in track.baseline_thumb.iter_mut().zip(curr_thumb.iter()) {
                    *b = *b * inv_alpha + c * base_alpha;
                }

                track.last_update_ns = meta.timestamp_ns;
                track.last_update_seq = meta.sequence;
                idx
            } else {
                let curr_thumb = extract_mouth_thumb(frame.as_slice(), w, px, py, pw, ph);
                self.tracks.push(MouthTrack {
                    roi_id: roi.id,
                    smooth_cx: target_cx,
                    smooth_cy: target_cy,
                    smooth_w: target_w,
                    smooth_h: target_h,
                    det_cx: raw_det_cx,
                    det_cy: raw_det_cy,
                    det_w: raw_det_w,
                    det_h: raw_det_h,
                    baseline_thumb: curr_thumb,
                    motion_ema: 0.0,
                    last_update_ns: meta.timestamp_ns,
                    last_update_seq: meta.sequence,
                    pulse_state: PulseState::Idle,
                    seen_this_frame: true,
                });
                self.tracks.len() - 1
            };

            let track = &mut self.tracks[track_idx];
            let pulse_weight = advance_pulse_state(track, meta, &params);
            let effective_blend = pulse_weight * params.max_blur_blend;

            if effective_blend > 0.01 {
                if let Some((bx, by, bw, bh)) = smoothed_rect(
                    track.smooth_cx,
                    track.smooth_cy,
                    track.smooth_w,
                    track.smooth_h,
                    w,
                    h,
                ) {
                    apply_feathered_inplace_blur(
                        frame,
                        bx,
                        by,
                        bw,
                        bh,
                        params,
                        effective_blend,
                        scratch,
                    );
                }
            }
        }

        self.tracks.retain(|t| t.seen_this_frame);
    }
}

#[inline]
fn elapsed_ns(start_ns: u64, start_seq: u64, cur_ns: u64, cur_seq: u64) -> u64 {
    if cur_ns > start_ns {
        cur_ns - start_ns
    } else if cur_seq > start_seq {
        (cur_seq - start_seq).saturating_mul(FALLBACK_FRAME_NS)
    } else {
        0
    }
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn advance_pulse_state(track: &mut MouthTrack, meta: &FrameMeta, params: &LipReadingParams) -> f32 {
    if let PulseState::Cooldown {
        start_ns,
        start_seq,
    } = track.pulse_state
    {
        let dt = elapsed_ns(start_ns, start_seq, meta.timestamp_ns, meta.sequence);
        if dt >= params.cooldown_ns {
            track.pulse_state = PulseState::Idle;
        }
    }

    if let PulseState::Idle = track.pulse_state {
        if track.motion_ema >= params.motion_thresh {
            track.pulse_state = PulseState::Pulsing {
                start_ns: meta.timestamp_ns,
                start_seq: meta.sequence,
            };
        }
    }

    match track.pulse_state {
        PulseState::Idle | PulseState::Cooldown { .. } => 0.0,
        PulseState::Pulsing {
            start_ns,
            start_seq,
        } => {
            let elapsed = elapsed_ns(start_ns, start_seq, meta.timestamp_ns, meta.sequence);
            if elapsed >= params.pulse_total_ns {
                track.pulse_state = PulseState::Cooldown {
                    start_ns: meta.timestamp_ns,
                    start_seq: meta.sequence,
                };
                return 0.0;
            }

            if elapsed < params.fade_in_ns {
                let ramp =
                    ((elapsed + FALLBACK_FRAME_NS) as f32 / params.fade_in_ns.max(1) as f32)
                        .clamp(0.0, 1.0);
                smoothstep(ramp)
            } else {
                let remaining = params.pulse_total_ns - elapsed;
                if remaining < params.fade_out_ns {
                    let t = (remaining as f32 / params.fade_out_ns.max(1) as f32).clamp(0.0, 1.0);
                    smoothstep(t)
                } else {
                    1.0
                }
            }
        }
    }
}

fn smoothed_rect(
    cx: f32,
    cy: f32,
    rw: f32,
    rh: f32,
    frame_w: u32,
    frame_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let x0 = ((cx - rw * 0.5).round() as i64).clamp(0, frame_w as i64) as u32;
    let y0 = ((cy - rh * 0.5).round() as i64).clamp(0, frame_h as i64) as u32;
    let x1 = ((cx + rw * 0.5).round() as i64).clamp(0, frame_w as i64) as u32;
    let y1 = ((cy + rh * 0.5).round() as i64).clamp(0, frame_h as i64) as u32;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 4 || bh < 4 {
        None
    } else {
        Some((x0, y0, bw, bh))
    }
}

/// Spatial nearest-neighbor match so YuNet confidence reordering does not swap tracks between faces.
fn find_matching_track(
    tracks: &[MouthTrack],
    cx: f32,
    cy: f32,
    rw: f32,
    rh: f32,
) -> Option<usize> {
    let mut best_idx = None;
    let mut best_dist_sq = f32::MAX;

    for (idx, track) in tracks.iter().enumerate() {
        if track.seen_this_frame {
            continue;
        }
        let w_ratio = rw / track.smooth_w.max(1.0);
        let h_ratio = rh / track.smooth_h.max(1.0);
        if !(0.5..=2.0).contains(&w_ratio) || !(0.5..=2.0).contains(&h_ratio) {
            continue;
        }

        let max_dim = rw.max(rh).max(track.smooth_w).max(track.smooth_h);
        let max_dist = 0.75 * max_dim;
        let dx = cx - track.smooth_cx;
        let dy = cy - track.smooth_cy;
        let dist_sq = dx * dx + dy * dy;
        if dist_sq <= max_dist * max_dist && dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best_idx = Some(idx);
        }
    }

    best_idx
}

/// Downsample luma inside `(px, py, pw, ph)` into a lightly pre-smoothed, zero-mean 16x8 thumbnail.
fn extract_mouth_thumb(
    rgb: &[u8],
    frame_w: u32,
    px: u32,
    py: u32,
    pw: u32,
    ph: u32,
) -> [f32; THUMB_LEN] {
    let mut raw = [0.0f32; THUMB_LEN];
    let fw = frame_w as usize;
    let px = px as usize;
    let py = py as usize;
    let pw = pw as usize;
    let ph = ph as usize;

    for ty in 0..THUMB_H {
        let y0 = (ty * ph) / THUMB_H;
        let y1 = (((ty + 1) * ph) / THUMB_H).max(y0 + 1).min(ph);
        for tx in 0..THUMB_W {
            let x0 = (tx * pw) / THUMB_W;
            let x1 = (((tx + 1) * pw) / THUMB_W).max(x0 + 1).min(pw);

            let mut luma_sum = 0u32;
            let mut count = 0u32;
            for ly in y0..y1 {
                let row = (py + ly) * fw + px;
                for lx in x0..x1 {
                    let off = (row + lx) * 3;
                    let luma = (77 * rgb[off] as u32
                        + 150 * rgb[off + 1] as u32
                        + 29 * rgb[off + 2] as u32)
                        >> 8;
                    luma_sum += luma;
                    count += 1;
                }
            }
            raw[ty * THUMB_W + tx] = luma_sum as f32 / count.max(1) as f32;
        }
    }

    // Separable [0.25, 0.5, 0.25] smoothing removes sub-cell aliasing from sharp lip lines.
    let mut tmp = [0.0f32; THUMB_LEN];
    for y in 0..THUMB_H {
        let row = y * THUMB_W;
        for x in 0..THUMB_W {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(THUMB_W - 1);
            tmp[row + x] = 0.25 * raw[row + xm] + 0.5 * raw[row + x] + 0.25 * raw[row + xp];
        }
    }

    let mut thumb = [0.0f32; THUMB_LEN];
    let mut mean_sum = 0.0f32;
    for y in 0..THUMB_H {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(THUMB_H - 1);
        for x in 0..THUMB_W {
            let val = 0.25 * tmp[ym * THUMB_W + x]
                + 0.5 * tmp[y * THUMB_W + x]
                + 0.25 * tmp[yp * THUMB_W + x];
            thumb[y * THUMB_W + x] = val;
            mean_sum += val;
        }
    }

    let mean = mean_sum / THUMB_LEN as f32;
    for v in &mut thumb {
        *v -= mean;
    }
    thumb
}

/// 5x5 half-cell bilinear shift-aligned minimum MAD over the 14x6 interior to absorb ROI jitter.
fn shift_aligned_mad(curr: &[f32; THUMB_LEN], base: &[f32; THUMB_LEN]) -> f32 {
    const SHIFT_STEPS: [f32; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let mut min_mad = f32::MAX;
    let interior_count = ((THUMB_W - 2) * (THUMB_H - 2)) as f32;

    for &dy in &SHIFT_STEPS {
        for &dx in &SHIFT_STEPS {
            let mut sum = 0.0f32;
            for y in 1..(THUMB_H - 1) {
                let sy = (y as f32 + dy).clamp(0.0, (THUMB_H - 1) as f32);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(THUMB_H - 1);
                let fy = sy - y0 as f32;
                let inv_fy = 1.0 - fy;

                for x in 1..(THUMB_W - 1) {
                    let sx = (x as f32 + dx).clamp(0.0, (THUMB_W - 1) as f32);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(THUMB_W - 1);
                    let fx = sx - x0 as f32;
                    let inv_fx = 1.0 - fx;

                    let base_val = base[y0 * THUMB_W + x0] * (inv_fx * inv_fy)
                        + base[y0 * THUMB_W + x1] * (fx * inv_fy)
                        + base[y1 * THUMB_W + x0] * (inv_fx * fy)
                        + base[y1 * THUMB_W + x1] * (fx * fy);

                    sum += (curr[y * THUMB_W + x] - base_val).abs();
                }
            }
            let mad = sum / interior_count;
            if mad < min_mad {
                min_mad = mad;
            }
        }
    }

    min_mad
}

#[allow(clippy::too_many_arguments)]
fn apply_feathered_inplace_blur(
    frame: &mut PreallocatedFrame,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    params: LipReadingParams,
    effective_blend: f32,
    scratch: &mut RoiScratchpad,
) {
    let frame_w = frame.width() as usize;
    let frame_h = frame.height() as usize;
    let rx_u = rx as usize;
    let ry_u = ry as usize;
    let rw_u = rw as usize;
    let rh_u = rh as usize;
    if rw_u < 4 || rh_u < 4 || rx_u + rw_u > frame_w || ry_u + rh_u > frame_h {
        return;
    }

    let n_bytes = rw_u * rh_u * 3;
    let buf = scratch.ensure_len(2 * n_bytes);
    let (cur_buf, tmp_buf) = buf.split_at_mut(n_bytes);

    copy_roi_from_frame(frame.as_slice(), frame_w, rx_u, ry_u, rw_u, rh_u, cur_buf);

    let min_dim = rw_u.min(rh_u);
    let radius = ((min_dim as f32 * params.blur_frac).round() as usize)
        .clamp(params.blur_min_radius, params.blur_max_radius)
        .min((min_dim / 2).max(1));

    for _ in 0..params.blur_passes {
        box_blur_horizontal(cur_buf, tmp_buf, rw_u, rh_u, radius);
        box_blur_vertical(tmp_buf, cur_buf, rw_u, rh_u, radius);
    }

    composite_feathered_ellipse(
        frame.as_mut_slice(),
        frame_w,
        rx_u,
        ry_u,
        rw_u,
        rh_u,
        cur_buf,
        params.inner_r,
        effective_blend,
    );
}

fn copy_roi_from_frame(
    frame_rgb: &[u8],
    frame_w: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    dst: &mut [u8],
) {
    let row_bytes = rw * 3;
    for ly in 0..rh {
        let src_off = ((ry + ly) * frame_w + rx) * 3;
        let dst_off = ly * row_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&frame_rgb[src_off..src_off + row_bytes]);
    }
}

fn box_blur_horizontal(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let win = (2 * radius + 1) as u32;
    let half_win = win / 2;
    let max_x = (w - 1) as isize;
    let rad_i = radius as isize;

    for y in 0..h {
        let row_off = y * w * 3;
        let mut sum_r = 0u32;
        let mut sum_g = 0u32;
        let mut sum_b = 0u32;

        for dx in -rad_i..=rad_i {
            let sx = dx.clamp(0, max_x) as usize;
            let p = row_off + sx * 3;
            sum_r += src[p] as u32;
            sum_g += src[p + 1] as u32;
            sum_b += src[p + 2] as u32;
        }

        for x in 0..w {
            let dst_p = row_off + x * 3;
            dst[dst_p] = ((sum_r + half_win) / win) as u8;
            dst[dst_p + 1] = ((sum_g + half_win) / win) as u8;
            dst[dst_p + 2] = ((sum_b + half_win) / win) as u8;

            if x + 1 < w {
                let out_x = (x as isize - rad_i).clamp(0, max_x) as usize;
                let in_x = (x + radius + 1).min(w - 1);
                let out_p = row_off + out_x * 3;
                let in_p = row_off + in_x * 3;
                sum_r = sum_r + src[in_p] as u32 - src[out_p] as u32;
                sum_g = sum_g + src[in_p + 1] as u32 - src[out_p + 1] as u32;
                sum_b = sum_b + src[in_p + 2] as u32 - src[out_p + 2] as u32;
            }
        }
    }
}

fn box_blur_vertical(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let win = (2 * radius + 1) as u32;
    let half_win = win / 2;
    let max_y = (h - 1) as isize;
    let rad_i = radius as isize;
    let row_stride = w * 3;

    for x in 0..w {
        let col_off = x * 3;
        let mut sum_r = 0u32;
        let mut sum_g = 0u32;
        let mut sum_b = 0u32;

        for dy in -rad_i..=rad_i {
            let sy = dy.clamp(0, max_y) as usize;
            let p = sy * row_stride + col_off;
            sum_r += src[p] as u32;
            sum_g += src[p + 1] as u32;
            sum_b += src[p + 2] as u32;
        }

        for y in 0..h {
            let dst_p = y * row_stride + col_off;
            dst[dst_p] = ((sum_r + half_win) / win) as u8;
            dst[dst_p + 1] = ((sum_g + half_win) / win) as u8;
            dst[dst_p + 2] = ((sum_b + half_win) / win) as u8;

            if y + 1 < h {
                let out_y = (y as isize - rad_i).clamp(0, max_y) as usize;
                let in_y = (y + radius + 1).min(h - 1);
                let out_p = out_y * row_stride + col_off;
                let in_p = in_y * row_stride + col_off;
                sum_r = sum_r + src[in_p] as u32 - src[out_p] as u32;
                sum_g = sum_g + src[in_p + 1] as u32 - src[out_p + 1] as u32;
                sum_b = sum_b + src[in_p + 2] as u32 - src[out_p + 2] as u32;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn composite_feathered_ellipse(
    frame_rgb: &mut [u8],
    frame_w: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    blurred_roi: &[u8],
    inner_r: f32,
    effective_blend: f32,
) {
    let half_w = rw as f32 * 0.5;
    let half_h = rh as f32 * 0.5;
    let inv_half_w = 1.0 / half_w;
    let inv_half_h = 1.0 / half_h;
    let inner_sq = inner_r * inner_r;
    let feather_span = (1.0 - inner_r).max(1e-4);

    for ly in 0..rh {
        let ny = ((ly as f32 + 0.5) - half_h) * inv_half_h;
        let ny_sq = ny * ny;
        let dst_row = (ry + ly) * frame_w + rx;
        let src_row = ly * rw;

        for lx in 0..rw {
            let nx = ((lx as f32 + 0.5) - half_w) * inv_half_w;
            let d_sq = nx * nx + ny_sq;
            if d_sq >= 1.0 {
                continue;
            }

            let ellipse_w = if d_sq <= inner_sq {
                1.0
            } else {
                let d = d_sq.sqrt();
                smoothstep((1.0 - d) / feather_span)
            };
            let alpha = (ellipse_w * effective_blend).clamp(0.0, 1.0);
            let inv = 1.0 - alpha;

            let src_off = (src_row + lx) * 3;
            let dst_off = (dst_row + lx) * 3;
            frame_rgb[dst_off] = (frame_rgb[dst_off] as f32 * inv
                + blurred_roi[src_off] as f32 * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            frame_rgb[dst_off + 1] = (frame_rgb[dst_off + 1] as f32 * inv
                + blurred_roi[src_off + 1] as f32 * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            frame_rgb[dst_off + 2] = (frame_rgb[dst_off + 2] as f32 * inv
                + blurred_roi[src_off + 2] as f32 * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roi::{NormRect, TrackedRoi};

    fn make_solid_frame(w: u32, h: u32, rgb: [u8; 3]) -> PreallocatedFrame {
        let mut frame = PreallocatedFrame::new(w, h);
        for px in frame.as_mut_slice().chunks_exact_mut(3) {
            px.copy_from_slice(&rgb);
        }
        frame
    }

    fn paint_rect(
        frame: &mut PreallocatedFrame,
        rx: u32,
        ry: u32,
        rw: u32,
        rh: u32,
        rgb: [u8; 3],
    ) {
        let fw_u32 = frame.width();
        let fh_u32 = frame.height();
        let fw = fw_u32 as usize;
        let data = frame.as_mut_slice();
        for y in ry..(ry + rh).min(fh_u32) {
            for x in rx..(rx + rw).min(fw_u32) {
                let off = ((y as usize) * fw + (x as usize)) * 3;
                data[off..off + 3].copy_from_slice(&rgb);
            }
        }
    }

    /// Paint a static textured mouth scene (skin + closed lip line) with optional brightness shift.
    fn make_closed_mouth_frame(w: u32, h: u32, mx: u32, my: u32, mw: u32, mh: u32, luma_delta: i16) -> PreallocatedFrame {
        let add = |v: u8| -> u8 { (v as i16 + luma_delta).clamp(0, 255) as u8 };
        let mut f = make_solid_frame(w, h, [add(160), add(120), add(100)]);
        // Outer lip band
        paint_rect(
            &mut f,
            mx + 4,
            my + mh / 4,
            mw.saturating_sub(8),
            mh / 2,
            [add(145), add(75), add(75)],
        );
        // Thin dark closed-mouth crease
        paint_rect(
            &mut f,
            mx + 6,
            my + mh / 2 - 1,
            mw.saturating_sub(12),
            2,
            [add(60), add(30), add(30)],
        );
        f
    }

    /// Paint an open-mouth talking scene with high-contrast teeth/cavity inside the mouth.
    fn make_open_mouth_frame(w: u32, h: u32, mx: u32, my: u32, mw: u32, mh: u32) -> PreallocatedFrame {
        let mut f = make_solid_frame(w, h, [160, 120, 100]);
        // Open dark mouth cavity
        paint_rect(&mut f, mx + 4, my + 2, mw.saturating_sub(8), mh.saturating_sub(4), [25, 15, 20]);
        // High-contrast teeth stripes
        for y in (my + 4)..(my + mh - 4) {
            for x in (mx + 6)..(mx + mw - 6) {
                if (x + y) % 2 == 0 {
                    let off = ((y as usize) * (w as usize) + (x as usize)) * 3;
                    f.as_mut_slice()[off..off + 3].copy_from_slice(&[235, 230, 225]);
                }
            }
        }
        f
    }

    fn pixel_at(frame: &PreallocatedFrame, x: u32, y: u32) -> [u8; 3] {
        let off = ((y as usize) * (frame.width() as usize) + (x as usize)) * 3;
        let s = frame.as_slice();
        [s[off], s[off + 1], s[off + 2]]
    }

    fn mouth_contrast(frame: &PreallocatedFrame, x0: u32, y0: u32, x1: u32, y1: u32) -> u32 {
        let mut total = 0u32;
        for y in y0..y1 {
            for x in x0..x1 {
                let a = pixel_at(frame, x, y)[0] as i32;
                let b = pixel_at(frame, x + 1, y)[0] as i32;
                total += (a - b).unsigned_abs();
            }
        }
        total
    }

    fn mouth_roi(id: u32, x: u32, y: u32, w: u32, h: u32, fw: u32, fh: u32) -> TrackedRoi {
        TrackedRoi {
            id,
            kind: RoiKind::Mouth,
            rect: NormRect::new(
                x as f32 / fw as f32,
                y as f32 / fh as f32,
                w as f32 / fw as f32,
                h as f32 / fh as f32,
            ),
            vx: 0.0,
            vy: 0.0,
            confidence: 0.95,
            age_frames: 1,
        }
    }

    fn make_meta(w: u32, h: u32, sequence: u64, timestamp_ms: u64) -> FrameMeta {
        FrameMeta {
            width: w,
            height: h,
            sequence,
            timestamp_ns: timestamp_ms * 1_000_000,
        }
    }

    #[test]
    fn empty_rois_leaves_frame_completely_untouched() {
        let mut def = LipReadingDefense::default();
        assert!(def.is_implemented());

        let mut frame = make_solid_frame(64, 64, [110, 90, 80]);
        paint_rect(&mut frame, 20, 20, 24, 16, [220, 40, 40]);
        let before = frame.as_slice().to_vec();

        let mut scratch = RoiScratchpad::new(0);
        def.apply(
            &mut frame,
            &make_meta(64, 64, 1, 0),
            &DetectionSnapshot::default(),
            Intensity::High,
            &mut scratch,
        );

        assert_eq!(frame.as_slice(), before.as_slice());
    }

    #[test]
    fn stationary_mouth_with_roi_jitter_and_lighting_shift_stays_untouched() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);

        // Simulate 15 frames of a silent mouth with +-2-4px YuNet box jitter and global lighting drift.
        let jitters: [(i32, i32, i16); 15] = [
            (0, 0, 0),
            (2, 1, 4),
            (-2, 0, 8),
            (1, -2, 12),
            (-4, 1, 15),
            (4, 2, 10),
            (0, -1, 5),
            (-2, -1, 0),
            (3, 0, -6),
            (-1, 2, -10),
            (2, -2, -8),
            (0, 1, -4),
            (-3, 0, 0),
            (1, 1, 6),
            (0, 0, 2),
        ];

        for (i, &(dx, dy, luma_delta)) in jitters.iter().enumerate() {
            let mut frame = make_closed_mouth_frame(128, 128, 40, 56, 48, 24, luma_delta);
            let before = frame.as_slice().to_vec();
            let rx = (40i32 + dx) as u32;
            let ry = (56i32 + dy) as u32;
            let rois = DetectionSnapshot {
                sequence: i as u64 + 1,
                rois: vec![mouth_roi(4, rx, ry, 48, 24, 128, 128)],
            };

            def.apply(
                &mut frame,
                &make_meta(128, 128, i as u64 + 1, (i as u64) * 33),
                &rois,
                Intensity::High,
                &mut scratch,
            );

            assert_eq!(
                frame.as_slice(),
                before.as_slice(),
                "stationary mouth was modified on jittered frame {i}"
            );
        }
    }

    #[test]
    fn speaking_mouth_triggers_periodic_blur_pulse_and_cooldown() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);
        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![mouth_roi(4, 32, 48, 64, 32, 128, 128)],
        };

        // Frame 1 (t=0ms): closed baseline (untouched)
        let mut f_base = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        let base_before = f_base.as_slice().to_vec();
        def.apply(&mut f_base, &make_meta(128, 128, 1, 0), &rois, Intensity::Low, &mut scratch);
        assert_eq!(f_base.as_slice(), base_before.as_slice());

        // Speaking frames at t=33ms and t=66ms -> triggers pulse (pulse_total=320ms, cooldown=480ms).
        let raw_open = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        let raw_contrast = mouth_contrast(&raw_open, 42, 56, 86, 72);

        let mut f2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        def.apply(&mut f2, &make_meta(128, 128, 2, 33), &rois, Intensity::Low, &mut scratch);

        // Peak of pulse 1 at t=150ms: must be noticeably blurred.
        let mut f_peak1 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        def.apply(&mut f_peak1, &make_meta(128, 128, 3, 150), &rois, Intensity::Low, &mut scratch);
        let peak1_contrast = mouth_contrast(&f_peak1, 42, 56, 86, 72);
        assert!(
            peak1_contrast < raw_contrast / 2,
            "expected blur at pulse peak ({peak1_contrast} vs raw {raw_contrast})"
        );

        // End of pulse 1 at t=360ms -> enters Cooldown, frame returns crisp.
        let mut f_end = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        let end_before = f_end.as_slice().to_vec();
        def.apply(&mut f_end, &make_meta(128, 128, 4, 360), &rois, Intensity::Low, &mut scratch);
        assert_eq!(f_end.as_slice(), end_before.as_slice());

        // Still in Cooldown at t=600ms (240ms < 480ms cooldown) -> crisp even while alternating mouth.
        let mut f_cool = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        let cool_before = f_cool.as_slice().to_vec();
        def.apply(&mut f_cool, &make_meta(128, 128, 5, 600), &rois, Intensity::Low, &mut scratch);
        assert_eq!(f_cool.as_slice(), cool_before.as_slice());

        // After cooldown expires (t=900ms) and continued articulation -> triggers pulse 2.
        let mut f_retrigger = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        def.apply(&mut f_retrigger, &make_meta(128, 128, 6, 900), &rois, Intensity::Low, &mut scratch);
        let mut f_peak2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        def.apply(&mut f_peak2, &make_meta(128, 128, 7, 1020), &rois, Intensity::Low, &mut scratch);
        let peak2_contrast = mouth_contrast(&f_peak2, 42, 56, 86, 72);
        assert!(
            peak2_contrast < raw_contrast / 2,
            "expected second blur pulse after cooldown ({peak2_contrast} vs raw {raw_contrast})"
        );
    }

    #[test]
    fn stopping_speech_returns_to_untouched_live_mouth() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);
        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![mouth_roi(4, 32, 48, 64, 32, 128, 128)],
        };

        let mut f1 = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        def.apply(&mut f1, &make_meta(128, 128, 1, 0), &rois, Intensity::Medium, &mut scratch);

        let mut f2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        def.apply(&mut f2, &make_meta(128, 128, 2, 33), &rois, Intensity::Medium, &mut scratch);

        // User closes mouth and stays silent through pulse + cooldown.
        for step in 3..40u64 {
            let mut f = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
            let before = f.as_slice().to_vec();
            def.apply(
                &mut f,
                &make_meta(128, 128, step, step * 33),
                &rois,
                Intensity::Medium,
                &mut scratch,
            );
            if step >= 20 {
                assert_eq!(
                    f.as_slice(),
                    before.as_slice(),
                    "expected silent mouth to remain untouched at step {step}"
                );
            }
        }
    }

    #[test]
    fn higher_intensity_blurs_more_strongly_and_triggers_more_readily() {
        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![mouth_roi(4, 32, 48, 64, 32, 128, 128)],
        };
        let mut scratch = RoiScratchpad::new(0);

        // 1. Blur strength comparison at pulse peak.
        let mut low_def = LipReadingDefense::default();
        let mut f_low1 = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        low_def.apply(&mut f_low1, &make_meta(128, 128, 1, 0), &rois, Intensity::Low, &mut scratch);
        let mut f_low2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        low_def.apply(&mut f_low2, &make_meta(128, 128, 2, 33), &rois, Intensity::Low, &mut scratch);
        let mut f_low3 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        low_def.apply(&mut f_low3, &make_meta(128, 128, 3, 150), &rois, Intensity::Low, &mut scratch);

        let mut high_def = LipReadingDefense::default();
        let mut f_high1 = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        high_def.apply(&mut f_high1, &make_meta(128, 128, 1, 0), &rois, Intensity::High, &mut scratch);
        let mut f_high2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        high_def.apply(&mut f_high2, &make_meta(128, 128, 2, 33), &rois, Intensity::High, &mut scratch);
        let mut f_high3 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        high_def.apply(&mut f_high3, &make_meta(128, 128, 3, 150), &rois, Intensity::High, &mut scratch);

        let low_c = mouth_contrast(&f_low3, 42, 56, 86, 72);
        let high_c = mouth_contrast(&f_high3, 42, 56, 86, 72);
        assert!(
            high_c < low_c,
            "expected High blur contrast ({high_c}) < Low blur contrast ({low_c})"
        );

        // 2. Sensitivity comparison on subtle mouth parting: High triggers, Low ignores.
        let make_subtle_shift = || {
            let mut f = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
            paint_rect(&mut f, 44, 60, 40, 8, [65, 35, 35]);
            f
        };
        let mut low_s = LipReadingDefense::default();
        let mut high_s = LipReadingDefense::default();

        let mut base_l = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        let mut base_h = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        low_s.apply(&mut base_l, &make_meta(128, 128, 1, 0), &rois, Intensity::Low, &mut scratch);
        high_s.apply(&mut base_h, &make_meta(128, 128, 1, 0), &rois, Intensity::High, &mut scratch);

        let mut low_triggered = false;
        let mut high_triggered = false;
        for step in 2..=4u64 {
            let mut sub_l = make_subtle_shift();
            let sub_l_before = sub_l.as_slice().to_vec();
            low_s.apply(
                &mut sub_l,
                &make_meta(128, 128, step, (step - 1) * 33),
                &rois,
                Intensity::Low,
                &mut scratch,
            );
            if sub_l.as_slice() != sub_l_before.as_slice() {
                low_triggered = true;
            }

            let mut sub_h = make_subtle_shift();
            let sub_h_before = sub_h.as_slice().to_vec();
            high_s.apply(
                &mut sub_h,
                &make_meta(128, 128, step, (step - 1) * 33),
                &rois,
                Intensity::High,
                &mut scratch,
            );
            if sub_h.as_slice() != sub_h_before.as_slice() {
                high_triggered = true;
            }
        }

        assert!(!low_triggered, "expected Low intensity to ignore subtle mouth motion");
        assert!(high_triggered, "expected High intensity to trigger on subtle mouth motion");
    }

    #[test]
    fn ignores_non_mouth_rois_and_preserves_distant_pixels() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);

        let non_mouth = DetectionSnapshot {
            sequence: 1,
            rois: vec![
                TrackedRoi {
                    id: 1,
                    kind: RoiKind::Glasses,
                    rect: NormRect::new(0.2, 0.2, 0.4, 0.2),
                    vx: 0.0,
                    vy: 0.0,
                    confidence: 0.9,
                    age_frames: 1,
                },
                TrackedRoi {
                    id: 2,
                    kind: RoiKind::LeftEye,
                    rect: NormRect::new(0.5, 0.2, 0.1, 0.1),
                    vx: 0.0,
                    vy: 0.0,
                    confidence: 0.9,
                    age_frames: 1,
                },
            ],
        };

        let mut f1 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        let before = f1.as_slice().to_vec();
        def.apply(&mut f1, &make_meta(128, 128, 1, 0), &non_mouth, Intensity::High, &mut scratch);
        assert_eq!(f1.as_slice(), before.as_slice());

        // With an active talking Mouth ROI, a distant pixel marker remains completely untouched.
        let mouth = DetectionSnapshot {
            sequence: 2,
            rois: vec![mouth_roi(4, 32, 48, 64, 32, 128, 128)],
        };
        let mut f_base = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        def.apply(&mut f_base, &make_meta(128, 128, 1, 0), &mouth, Intensity::High, &mut scratch);

        let mut f2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        paint_rect(&mut f2, 4, 4, 4, 4, [10, 240, 200]);
        def.apply(&mut f2, &make_meta(128, 128, 2, 33), &mouth, Intensity::High, &mut scratch);
        assert_eq!(pixel_at(&f2, 5, 5), [10, 240, 200]);
    }

    #[test]
    fn reset_clears_active_pulse_and_motion_state() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);
        let rois = DetectionSnapshot {
            sequence: 1,
            rois: vec![mouth_roi(4, 32, 48, 64, 32, 128, 128)],
        };

        let mut f1 = make_closed_mouth_frame(128, 128, 32, 48, 64, 32, 0);
        def.apply(&mut f1, &make_meta(128, 128, 1, 0), &rois, Intensity::High, &mut scratch);

        let mut f2 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        let f2_before = f2.as_slice().to_vec();
        def.apply(&mut f2, &make_meta(128, 128, 2, 33), &rois, Intensity::High, &mut scratch);
        assert_ne!(f2.as_slice(), f2_before.as_slice());

        def.reset();

        // After reset, the first open-mouth frame establishes a fresh baseline and stays untouched.
        let mut f3 = make_open_mouth_frame(128, 128, 32, 48, 64, 32);
        let f3_before = f3.as_slice().to_vec();
        def.apply(&mut f3, &make_meta(128, 128, 3, 66), &rois, Intensity::High, &mut scratch);
        assert_eq!(f3.as_slice(), f3_before.as_slice());
    }

    #[test]
    fn handles_multiple_faces_independently() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);

        let make_two_face_frame = |right_talking: bool| {
            let mut f = make_solid_frame(160, 80, [160, 120, 100]);
            // Left face (silent closed mouth)
            paint_rect(&mut f, 16, 30, 32, 14, [145, 75, 75]);
            paint_rect(&mut f, 18, 36, 28, 2, [60, 30, 30]);
            // Right face
            if right_talking {
                paint_rect(&mut f, 108, 26, 40, 22, [25, 15, 20]);
                for y in 28..46 {
                    for x in 110..146 {
                        if (x + y) % 2 == 0 {
                            let off = (y * 160 + x) * 3;
                            f.as_mut_slice()[off..off + 3].copy_from_slice(&[235, 230, 225]);
                        }
                    }
                }
            } else {
                paint_rect(&mut f, 112, 30, 32, 14, [145, 75, 75]);
                paint_rect(&mut f, 114, 36, 28, 2, [60, 30, 30]);
            }
            f
        };

        let rois1 = DetectionSnapshot {
            sequence: 1,
            rois: vec![
                mouth_roi(4, 12, 24, 40, 24, 160, 80),
                mouth_roi(8, 108, 24, 40, 24, 160, 80),
            ],
        };
        let mut f1 = make_two_face_frame(false);
        def.apply(&mut f1, &make_meta(160, 80, 1, 0), &rois1, Intensity::High, &mut scratch);

        // Swap ROI IDs on frame 2 while only the right face talks.
        let rois2 = DetectionSnapshot {
            sequence: 2,
            rois: vec![
                mouth_roi(4, 108, 24, 40, 24, 160, 80),
                mouth_roi(8, 12, 24, 40, 24, 160, 80),
            ],
        };
        let mut f2 = make_two_face_frame(true);
        let f2_raw = f2.as_slice().to_vec();
        def.apply(&mut f2, &make_meta(160, 80, 2, 33), &rois2, Intensity::High, &mut scratch);

        // Left silent mouth stays crisp and untouched; right talking mouth gets blurred.
        assert_eq!(pixel_at(&f2, 32, 36), [60, 30, 30]);
        assert_ne!(f2.as_slice(), f2_raw.as_slice());
        let right_raw_c = mouth_contrast(&make_two_face_frame(true), 114, 30, 142, 44);
        let right_blur_c = mouth_contrast(&f2, 114, 30, 142, 44);
        assert!(right_blur_c < right_raw_c);
    }

    #[test]
    fn handles_empty_tiny_and_edge_clamped_frames_safely() {
        let mut def = LipReadingDefense::default();
        let mut scratch = RoiScratchpad::new(0);

        let mut empty = PreallocatedFrame::new(0, 0);
        def.apply(
            &mut empty,
            &FrameMeta::default(),
            &DetectionSnapshot::default(),
            Intensity::High,
            &mut scratch,
        );

        let mut tiny = make_solid_frame(2, 2, [255, 255, 255]);
        def.apply(
            &mut tiny,
            &make_meta(2, 2, 1, 0),
            &DetectionSnapshot {
                sequence: 1,
                rois: vec![mouth_roi(1, 0, 0, 2, 2, 2, 2)],
            },
            Intensity::High,
            &mut scratch,
        );
        assert_eq!(pixel_at(&tiny, 0, 0), [255, 255, 255]);

        // Edge-clamped ROIs at top-left and bottom-right corners.
        let mut edge = make_solid_frame(32, 32, [140, 100, 60]);
        let edge_rois = DetectionSnapshot {
            sequence: 2,
            rois: vec![
                mouth_roi(1, 0, 0, 8, 6, 32, 32),
                mouth_roi(2, 24, 26, 8, 6, 32, 32),
            ],
        };
        def.apply(
            &mut edge,
            &make_meta(32, 32, 2, 100),
            &edge_rois,
            Intensity::High,
            &mut scratch,
        );
        assert_eq!(pixel_at(&edge, 4, 3), [140, 100, 60]);
        assert_eq!(pixel_at(&edge, 28, 29), [140, 100, 60]);
    }
}
