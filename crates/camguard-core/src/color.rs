use crate::CoreError;

/// Convert interleaved RGB24 (`width * height * 3`) to planar/semi-planar NV12 (BT.601 limited range).
///
/// `y_dst` must have length `width * height`, and `uv_dst` must have length `width * height / 2`.
/// Both `width` and `height` must be positive and even.
pub fn rgb24_to_nv12(
    rgb: &[u8],
    width: usize,
    height: usize,
    y_dst: &mut [u8],
    uv_dst: &mut [u8],
) -> Result<(), CoreError> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(CoreError::InvalidDimensions {
            width,
            height,
            reason: "NV12 requires non-zero even width and height",
        });
    }

    let pixel_count = width * height;
    let expected_rgb = pixel_count * 3;
    if rgb.len() != expected_rgb {
        return Err(CoreError::BufferLengthMismatch {
            expected: expected_rgb,
            actual: rgb.len(),
        });
    }
    if y_dst.len() != pixel_count {
        return Err(CoreError::BufferLengthMismatch {
            expected: pixel_count,
            actual: y_dst.len(),
        });
    }
    let expected_uv = pixel_count / 2;
    if uv_dst.len() != expected_uv {
        return Err(CoreError::BufferLengthMismatch {
            expected: expected_uv,
            actual: uv_dst.len(),
        });
    }

    // Single-pass 2x2 traversal keeps both RGB source rows hot in L1 cache while writing Y and UV.
    let row_stride = width * 3;
    let uv_row_bytes = width;
    for by in 0..(height / 2) {
        let r0_idx = by * 2;
        let row0 = &rgb[r0_idx * row_stride..(r0_idx + 1) * row_stride];
        let row1 = &rgb[(r0_idx + 1) * row_stride..(r0_idx + 2) * row_stride];
        let (y_row0, y_row1) = y_dst[r0_idx * width..(r0_idx + 2) * width].split_at_mut(width);
        let uv_row = &mut uv_dst[by * uv_row_bytes..(by + 1) * uv_row_bytes];

        for bx in 0..(width / 2) {
            let i0 = bx * 6;
            let x0 = bx * 2;

            let r00 = row0[i0] as i32;
            let g00 = row0[i0 + 1] as i32;
            let b00 = row0[i0 + 2] as i32;
            let r01 = row0[i0 + 3] as i32;
            let g01 = row0[i0 + 4] as i32;
            let b01 = row0[i0 + 5] as i32;

            let r10 = row1[i0] as i32;
            let g10 = row1[i0 + 1] as i32;
            let b10 = row1[i0 + 2] as i32;
            let r11 = row1[i0 + 3] as i32;
            let g11 = row1[i0 + 4] as i32;
            let b11 = row1[i0 + 5] as i32;

            y_row0[x0] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y_row0[x0 + 1] =
                (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y_row1[x0] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y_row1[x0 + 1] =
                (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16).clamp(0, 255) as u8;

            let r = (r00 + r01 + r10 + r11 + 2) >> 2;
            let g = (g00 + g01 + g10 + g11 + 2) >> 2;
            let b = (b00 + b01 + b10 + b11 + 2) >> 2;

            let u = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255);
            let v = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255);

            uv_row[x0] = u as u8;
            uv_row[x0 + 1] = v as u8;
        }
    }

    Ok(())
}

/// Convert interleaved RGB24 (`width * height * 3`) to packed YUYV / YUY2 (`width * height * 2`, BT.601 limited range).
///
/// `width` must be positive and even.
pub fn rgb24_to_yuyv(
    rgb: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
) -> Result<(), CoreError> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) {
        return Err(CoreError::InvalidDimensions {
            width,
            height,
            reason: "YUYV requires non-zero dimensions and even width",
        });
    }

    let expected_rgb = width * height * 3;
    if rgb.len() != expected_rgb {
        return Err(CoreError::BufferLengthMismatch {
            expected: expected_rgb,
            actual: rgb.len(),
        });
    }
    let expected_yuyv = width * height * 2;
    if dst.len() != expected_yuyv {
        return Err(CoreError::BufferLengthMismatch {
            expected: expected_yuyv,
            actual: dst.len(),
        });
    }

    for (pair, out) in rgb.chunks_exact(6).zip(dst.chunks_exact_mut(4)) {
        let r0 = pair[0] as i32;
        let g0 = pair[1] as i32;
        let b0 = pair[2] as i32;
        let r1 = pair[3] as i32;
        let g1 = pair[4] as i32;
        let b1 = pair[5] as i32;

        let y0 = (((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16).clamp(0, 255) as u8;
        let y1 = (((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16).clamp(0, 255) as u8;

        let r_avg = (r0 + r1 + 1) >> 1;
        let g_avg = (g0 + g1 + 1) >> 1;
        let b_avg = (b0 + b1 + 1) >> 1;

        let u = (((-38 * r_avg - 74 * g_avg + 112 * b_avg + 128) >> 8) + 128).clamp(0, 255) as u8;
        let v = (((112 * r_avg - 94 * g_avg - 18 * b_avg + 128) >> 8) + 128).clamp(0, 255) as u8;

        out[0] = y0;
        out[1] = u;
        out[2] = y1;
        out[3] = v;
    }

    Ok(())
}

/// Convert interleaved RGB24 into RGBA32 (alpha = 255) without allocating.
pub fn rgb24_to_rgba32(rgb: &[u8], dst: &mut [u8]) {
    for (src, out) in rgb.chunks_exact(3).zip(dst.chunks_exact_mut(4)) {
        out[0] = src[0];
        out[1] = src[1];
        out[2] = src[2];
        out[3] = 255;
    }
}

/// Downsample interleaved RGB24 by 2x2 box averaging directly into RGBA32 (`(src_w/2) * (src_h/2) * 4`).
pub fn rgb24_to_rgba32_half(rgb: &[u8], src_w: usize, src_h: usize, dst: &mut [u8]) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let row_stride = src_w * 3;
    for by in 0..dst_h {
        let row0 = &rgb[(by * 2) * row_stride..(by * 2 + 1) * row_stride];
        let row1 = &rgb[(by * 2 + 1) * row_stride..(by * 2 + 2) * row_stride];
        let out_row = &mut dst[by * dst_w * 4..(by + 1) * dst_w * 4];
        for bx in 0..dst_w {
            let i0 = bx * 6;
            let r = (row0[i0] as u16
                + row0[i0 + 3] as u16
                + row1[i0] as u16
                + row1[i0 + 3] as u16)
                >> 2;
            let g = (row0[i0 + 1] as u16
                + row0[i0 + 4] as u16
                + row1[i0 + 1] as u16
                + row1[i0 + 4] as u16)
                >> 2;
            let b = (row0[i0 + 2] as u16
                + row0[i0 + 5] as u16
                + row1[i0 + 2] as u16
                + row1[i0 + 5] as u16)
                >> 2;

            let o = bx * 4;
            out_row[o] = r as u8;
            out_row[o + 1] = g as u8;
            out_row[o + 2] = b as u8;
            out_row[o + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgb(w: usize, h: usize, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            v.extend_from_slice(&[r, g, b]);
        }
        v
    }

    #[test]
    fn nv12_black_and_white_reference() {
        let (w, h) = (4, 4);
        let mut y = vec![0u8; w * h];
        let mut uv = vec![0u8; w * h / 2];

        let black = solid_rgb(w, h, 0, 0, 0);
        rgb24_to_nv12(&black, w, h, &mut y, &mut uv).unwrap();
        assert!(y.iter().all(|&v| v == 16));
        assert!(uv.iter().all(|&v| v == 128));

        let white = solid_rgb(w, h, 255, 255, 255);
        rgb24_to_nv12(&white, w, h, &mut y, &mut uv).unwrap();
        assert!(y.iter().all(|&v| v == 235));
        assert!(uv.iter().all(|&v| v == 128));
    }

    #[test]
    fn nv12_primary_colors_sanity() {
        let (w, h) = (2, 2);
        let mut y = vec![0u8; w * h];
        let mut uv = vec![0u8; w * h / 2];

        // Pure red: Y ~ 82, U ~ 90, V ~ 240
        let red = solid_rgb(w, h, 255, 0, 0);
        rgb24_to_nv12(&red, w, h, &mut y, &mut uv).unwrap();
        assert!((80..=84).contains(&y[0]));
        assert!((88..=92).contains(&uv[0]));
        assert!((238..=242).contains(&uv[1]));

        // Pure blue: Y ~ 41, U ~ 240, V ~ 110
        let blue = solid_rgb(w, h, 0, 0, 255);
        rgb24_to_nv12(&blue, w, h, &mut y, &mut uv).unwrap();
        assert!((39..=43).contains(&y[0]));
        assert!((238..=242).contains(&uv[0]));
        assert!((108..=112).contains(&uv[1]));
    }

    #[test]
    fn yuyv_black_white_and_primary() {
        let (w, h) = (4, 2);
        let mut dst = vec![0u8; w * h * 2];

        let black = solid_rgb(w, h, 0, 0, 0);
        rgb24_to_yuyv(&black, w, h, &mut dst).unwrap();
        for px in dst.chunks_exact(4) {
            assert_eq!(px, [16, 128, 16, 128]);
        }

        let white = solid_rgb(w, h, 255, 255, 255);
        rgb24_to_yuyv(&white, w, h, &mut dst).unwrap();
        for px in dst.chunks_exact(4) {
            assert_eq!(px, [235, 128, 235, 128]);
        }

        let green = solid_rgb(w, h, 0, 255, 0);
        rgb24_to_yuyv(&green, w, h, &mut dst).unwrap();
        assert!((142..=147).contains(&dst[0]));
        assert!((52..=56).contains(&dst[1]));
        assert!((32..=36).contains(&dst[3]));
    }

    #[test]
    fn rejects_odd_dimensions() {
        let rgb = vec![0u8; 3 * 3 * 3];
        let mut y = vec![0u8; 9];
        let mut uv = vec![0u8; 4];
        assert!(matches!(
            rgb24_to_nv12(&rgb, 3, 3, &mut y, &mut uv),
            Err(CoreError::InvalidDimensions { .. })
        ));
        let mut yuyv = vec![0u8; 3 * 3 * 2];
        assert!(matches!(
            rgb24_to_yuyv(&rgb, 3, 3, &mut yuyv),
            Err(CoreError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn rgba_half_averages_2x2_block() {
        // 2x2 block: [0, 40, 80], [20, 60, 100], [40, 80, 120], [60, 100, 140]
        // Average = [30, 70, 110, 255]
        let rgb = vec![0, 40, 80, 20, 60, 100, 40, 80, 120, 60, 100, 140];
        let mut dst = vec![0u8; 4];
        rgb24_to_rgba32_half(&rgb, 2, 2, &mut dst);
        assert_eq!(dst, [30, 70, 110, 255]);
    }
}
