use crate::config::Intensity;
use crate::defenses::{DefenseId, DefenseModule};
use crate::frame::{FrameMeta, PreallocatedFrame, RoiScratchpad};
use crate::roi::{DetectionSnapshot, RoiKind};

#[derive(Debug, Clone, Copy)]
struct ReflectionParams {
    luma_thresh: u8,
    sat_max: u8,
    contrast_min: u8,
    dilate_px: usize,
    inpaint_radius: usize,
    blend_alpha: f32,
}

impl ReflectionParams {
    fn from_intensity(intensity: Intensity) -> Self {
        match intensity {
            Intensity::Low => Self {
                luma_thresh: 232,
                sat_max: 42,
                contrast_min: 14,
                dilate_px: 1,
                inpaint_radius: 8,
                blend_alpha: 0.72,
            },
            Intensity::Medium => Self {
                luma_thresh: 214,
                sat_max: 58,
                contrast_min: 10,
                dilate_px: 1,
                inpaint_radius: 12,
                blend_alpha: 0.86,
            },
            Intensity::High => Self {
                luma_thresh: 196,
                sat_max: 76,
                contrast_min: 7,
                dilate_px: 2,
                inpaint_radius: 16,
                blend_alpha: 0.96,
            },
        }
    }
}

/// Reflection Suppression module using specular glare detection, clamping, and inpainting
/// strictly within detected glasses or eye ROIs.
#[derive(Debug, Default)]
pub struct ReflectionDefense;

impl DefenseModule for ReflectionDefense {
    fn id(&self) -> DefenseId {
        DefenseId::Reflection
    }

    fn is_implemented(&self) -> bool {
        true
    }

    fn apply(
        &mut self,
        frame: &mut PreallocatedFrame,
        _meta: &FrameMeta,
        rois: &DetectionSnapshot,
        intensity: Intensity,
        scratch: &mut RoiScratchpad,
    ) {
        let w = frame.width();
        let h = frame.height();
        if w < 4 || h < 4 || frame.as_slice().len() != (w as usize) * (h as usize) * 3 {
            return;
        }

        let has_glasses = rois.rois.iter().any(|r| r.kind == RoiKind::Glasses);
        let has_eyes = rois
            .rois
            .iter()
            .any(|r| matches!(r.kind, RoiKind::LeftEye | RoiKind::RightEye));
        if !has_glasses && !has_eyes {
            return;
        }

        let params = ReflectionParams::from_intensity(intensity);

        for roi in &rois.rois {
            let matches_roi = if has_glasses {
                roi.kind == RoiKind::Glasses
            } else {
                matches!(roi.kind, RoiKind::LeftEye | RoiKind::RightEye)
            };
            if !matches_roi {
                continue;
            }

            let (px, py, pw, ph) = roi.rect.to_pixel_rect(w, h);
            if pw < 4 || ph < 4 {
                continue;
            }
            let pad_x = ((pw as f32) * 0.15).round() as u32;
            let pad_y = ((ph as f32) * 0.15).round() as u32;
            let rx = px.saturating_sub(pad_x);
            let ry = py.saturating_sub(pad_y);
            let rx_end = (px + pw).saturating_add(pad_x).min(w);
            let ry_end = (py + ph).saturating_add(pad_y).min(h);
            let rw = rx_end.saturating_sub(rx);
            let rh = ry_end.saturating_sub(ry);
            suppress_region(frame, rx, ry, rw, rh, params, scratch);
        }
    }
}

#[inline]
fn rgb_luma(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8) as u8
}

#[inline]
fn rgb_chroma(r: u8, g: u8, b: u8) -> u8 {
    r.max(g).max(b) - r.min(g).min(b)
}

fn suppress_region(
    frame: &mut PreallocatedFrame,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    params: ReflectionParams,
    scratch: &mut RoiScratchpad,
) {
    let frame_w = frame.width() as usize;
    let frame_h = frame.height() as usize;
    let rx = rx as usize;
    let ry = ry as usize;
    let rw = rw as usize;
    let rh = rh as usize;
    if rw < 4 || rh < 4 || rx + rw > frame_w || ry + rh > frame_h {
        return;
    }

    let n = rw * rh;
    let buf = scratch.ensure_len(2 * n);
    let (mask_raw, mask_dil) = buf.split_at_mut(n);

    let rgb = frame.as_mut_slice();

    // Pass 1: Detect bright low-saturation specular candidates inside the eye/glasses ROI.
    let mut candidate_count = 0usize;
    let mut min_x = rw;
    let mut max_x = 0usize;
    let mut min_y = rh;
    let mut max_y = 0usize;
    let mut bg_r = 0u64;
    let mut bg_g = 0u64;
    let mut bg_b = 0u64;
    let mut bg_count = 0u64;

    for ly in 0..rh {
        let fy = ry + ly;
        let row_base = (fy * frame_w + rx) * 3;
        let mask_base = ly * rw;
        for lx in 0..rw {
            let p = row_base + lx * 3;
            let r = rgb[p];
            let g = rgb[p + 1];
            let b = rgb[p + 2];
            let luma = rgb_luma(r, g, b);
            let chroma = rgb_chroma(r, g, b);

            if luma >= params.luma_thresh && chroma <= params.sat_max {
                mask_raw[mask_base + lx] = 1;
                candidate_count += 1;
                min_x = min_x.min(lx);
                max_x = max_x.max(lx);
                min_y = min_y.min(ly);
                max_y = max_y.max(ly);
            } else {
                mask_raw[mask_base + lx] = 0;
                bg_r += r as u64;
                bg_g += g as u64;
                bg_b += b as u64;
                bg_count += 1;
            }
        }
    }

    if candidate_count == 0 {
        return;
    }

    // Pass 2: Dilate mask by `dilate_px` within the tight candidate bounding box.
    mask_dil.fill(0);
    let dil = params.dilate_px as isize;
    for ly in min_y..=max_y {
        let base = ly * rw;
        for lx in min_x..=max_x {
            if mask_raw[base + lx] == 0 {
                continue;
            }
            let y0 = (ly as isize - dil).max(0) as usize;
            let y1 = (ly as isize + dil).min((rh - 1) as isize) as usize;
            let x0 = (lx as isize - dil).max(0) as usize;
            let x1 = (lx as isize + dil).min((rw - 1) as isize) as usize;
            for ny in y0..=y1 {
                mask_dil[ny * rw + x0..=ny * rw + x1].fill(1);
            }
        }
    }

    // Pass 3: 4-direction inverse-distance inpainting, specular clamping, and feathered blending.
    let exp_min_x = min_x.saturating_sub(params.dilate_px);
    let exp_max_x = (max_x + params.dilate_px).min(rw - 1);
    let exp_min_y = min_y.saturating_sub(params.dilate_px);
    let exp_max_y = (max_y + params.dilate_px).min(rh - 1);

    const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for ly in exp_min_y..=exp_max_y {
        let fy = ry + ly;
        for lx in exp_min_x..=exp_max_x {
            let idx = ly * rw + lx;
            if mask_dil[idx] == 0 {
                continue;
            }

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_luma = 0.0f32;
            let mut w_sum = 0.0f32;
            let mut dirs_found = 0usize;

            for &(dx, dy) in &DIRS {
                for step in 1..=params.inpaint_radius {
                    let sx = lx as isize + dx * step as isize;
                    let sy = ly as isize + dy * step as isize;
                    if sx < 0 || sy < 0 || sx >= rw as isize || sy >= rh as isize {
                        break;
                    }
                    let sx = sx as usize;
                    let sy = sy as usize;
                    if mask_dil[sy * rw + sx] == 0 {
                        let p = ((ry + sy) * frame_w + (rx + sx)) * 3;
                        let nr = rgb[p];
                        let ng = rgb[p + 1];
                        let nb = rgb[p + 2];
                        let weight = 1.0 / (step as f32);
                        sum_r += nr as f32 * weight;
                        sum_g += ng as f32 * weight;
                        sum_b += nb as f32 * weight;
                        sum_luma += rgb_luma(nr, ng, nb) as f32 * weight;
                        w_sum += weight;
                        dirs_found += 1;
                        break;
                    }
                }
            }

            let (mut fill_r, mut fill_g, mut fill_b, avg_neighbor_luma) =
                if dirs_found >= 1 && w_sum > 0.0 {
                    (
                        sum_r / w_sum,
                        sum_g / w_sum,
                        sum_b / w_sum,
                        (sum_luma / w_sum).round().clamp(0.0, 255.0) as u8,
                    )
                } else if bg_count > 0 {
                    let mr = (bg_r as f32) / (bg_count as f32);
                    let mg = (bg_g as f32) / (bg_count as f32);
                    let mb = (bg_b as f32) / (bg_count as f32);
                    let ml = rgb_luma(mr as u8, mg as u8, mb as u8);
                    (mr, mg, mb, ml)
                } else {
                    continue;
                };

            let dst_off = (fy * frame_w + (rx + lx)) * 3;
            let orig_r = rgb[dst_off];
            let orig_g = rgb[dst_off + 1];
            let orig_b = rgb[dst_off + 2];
            let orig_luma = rgb_luma(orig_r, orig_g, orig_b);

            if orig_luma < avg_neighbor_luma.saturating_add(params.contrast_min) {
                continue;
            }

            let fill_luma = (0.299 * fill_r + 0.587 * fill_g + 0.114 * fill_b).max(1.0);
            let max_fill_luma = avg_neighbor_luma.saturating_add(10) as f32;
            if fill_luma > max_fill_luma {
                let scale = max_fill_luma / fill_luma;
                fill_r *= scale;
                fill_g *= scale;
                fill_b *= scale;
            }

            let alpha = if mask_raw[idx] == 1 {
                params.blend_alpha
            } else {
                params.blend_alpha * 0.5
            };
            let inv = 1.0 - alpha;

            rgb[dst_off] = (orig_r as f32 * inv + fill_r * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgb[dst_off + 1] = (orig_g as f32 * inv + fill_g * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgb[dst_off + 2] = (orig_b as f32 * inv + fill_b * alpha)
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

    fn pixel_at(frame: &PreallocatedFrame, x: u32, y: u32) -> [u8; 3] {
        let off = ((y as usize) * (frame.width() as usize) + (x as usize)) * 3;
        let s = frame.as_slice();
        [s[off], s[off + 1], s[off + 2]]
    }

    fn glasses_roi(x: u32, y: u32, w: u32, h: u32, fw: u32, fh: u32) -> DetectionSnapshot {
        DetectionSnapshot {
            sequence: 1,
            rois: vec![TrackedRoi {
                id: 1,
                kind: RoiKind::Glasses,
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
            }],
        }
    }

    #[test]
    fn empty_rois_leaves_frame_completely_untouched() {
        let mut def = ReflectionDefense;
        assert!(def.is_implemented());

        let mut frame = make_solid_frame(64, 64, [70, 65, 60]);
        paint_rect(&mut frame, 27, 27, 10, 10, [252, 250, 248]);
        let before = frame.as_slice().to_vec();

        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 0,
        };
        let mut scratch = RoiScratchpad::new(0);
        def.apply(
            &mut frame,
            &meta,
            &DetectionSnapshot::default(),
            Intensity::High,
            &mut scratch,
        );

        assert_eq!(frame.as_slice(), before.as_slice());
    }

    #[test]
    fn suppresses_localized_specular_glare_inside_glasses_roi() {
        let mut def = ReflectionDefense;
        let mut frame = make_solid_frame(64, 64, [70, 65, 60]);
        // Spot 1 inside Glasses ROI
        paint_rect(&mut frame, 12, 12, 8, 8, [252, 250, 248]);
        // Spot 2 far outside Glasses ROI
        paint_rect(&mut frame, 48, 48, 8, 8, [252, 250, 248]);

        let rois = glasses_roi(8, 8, 16, 16, 64, 64);
        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 0,
        };
        let mut scratch = RoiScratchpad::new(0);
        def.apply(&mut frame, &meta, &rois, Intensity::Medium, &mut scratch);

        let [ir, ig, ib] = pixel_at(&frame, 16, 16);
        assert!(rgb_luma(ir, ig, ib) < 140);
        assert_eq!(pixel_at(&frame, 52, 52), [252, 250, 248]);
        assert_eq!(pixel_at(&frame, 2, 2), [70, 65, 60]);
    }

    #[test]
    fn higher_priority_suppresses_glare_more_strongly() {
        let mut def = ReflectionDefense;
        let meta = FrameMeta {
            width: 64,
            height: 64,
            sequence: 1,
            timestamp_ns: 0,
        };
        let rois = glasses_roi(20, 20, 24, 24, 64, 64);
        let mut scratch = RoiScratchpad::new(0);

        let mut low_frame = make_solid_frame(64, 64, [70, 65, 60]);
        paint_rect(&mut low_frame, 28, 28, 8, 8, [245, 245, 245]);
        def.apply(&mut low_frame, &meta, &rois, Intensity::Low, &mut scratch);

        let mut high_frame = make_solid_frame(64, 64, [70, 65, 60]);
        paint_rect(&mut high_frame, 28, 28, 8, 8, [245, 245, 245]);
        def.apply(&mut high_frame, &meta, &rois, Intensity::High, &mut scratch);

        let [lr, lg, lb] = pixel_at(&low_frame, 32, 32);
        let [hr, hg, hb] = pixel_at(&high_frame, 32, 32);
        assert!(
            rgb_luma(hr, hg, hb) < rgb_luma(lr, lg, lb),
            "expected High luma ({}) < Low luma ({})",
            rgb_luma(hr, hg, hb),
            rgb_luma(lr, lg, lb)
        );
    }

    #[test]
    fn handles_empty_and_tiny_frames_safely() {
        let mut def = ReflectionDefense;
        let rois = DetectionSnapshot::default();
        let mut scratch = RoiScratchpad::new(0);

        let mut empty = PreallocatedFrame::new(0, 0);
        def.apply(
            &mut empty,
            &FrameMeta::default(),
            &rois,
            Intensity::High,
            &mut scratch,
        );

        let mut tiny = make_solid_frame(2, 2, [255, 255, 255]);
        def.apply(
            &mut tiny,
            &FrameMeta {
                width: 2,
                height: 2,
                sequence: 1,
                timestamp_ns: 0,
            },
            &rois,
            Intensity::High,
            &mut scratch,
        );
        assert_eq!(pixel_at(&tiny, 0, 0), [255, 255, 255]);
    }
}
