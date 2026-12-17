use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Memory::{
    MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS,
};

use crate::guids::to_wide_null;
use crate::media_type::{NegotiatedFormat, OutputPixelFormat};

const FRAME_HEADER_SIZE: usize = 32;
const NUM_SLOTS: usize = 3;
const STATE_READY: u32 = 2;
const STATE_STOPPING: u32 = 3;

/// Exact C-ABI header matching `camguard-app` (`WinSharedMemSink`) and OBS `shared-memory-queue.c`.
#[repr(C)]
struct QueueHeader {
    write_idx: AtomicU32,
    read_idx: AtomicU32,
    state: AtomicU32,
    offsets: [u32; 3],
    queue_type: u32,
    cx: u32,
    cy: u32,
    interval: u64,
    reserved: [u32; 8],
}

/// Non-blocking reader for CamGuard's NV12 shared-memory ring buffer.
pub struct SharedMemReader {
    queue_name: String,
    handle: Option<HANDLE>,
    view: *const u8,
    last_probe: Instant,
}

unsafe impl Send for SharedMemReader {}

impl SharedMemReader {
    pub fn new(queue_name: impl Into<String>) -> Self {
        Self {
            queue_name: queue_name.into(),
            handle: None,
            view: null_mut(),
            last_probe: Instant::now() - Duration::from_secs(1),
        }
    }

    fn close_mapping(&mut self) {
        if !self.view.is_null() {
            unsafe {
                let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.view as *mut _,
                });
            }
            self.view = null_mut();
        }
        if let Some(handle) = self.handle.take() {
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
    }

    fn ensure_open(&mut self) -> bool {
        if !self.view.is_null() {
            return true;
        }
        if self.last_probe.elapsed() < Duration::from_millis(250) {
            return false;
        }
        self.last_probe = Instant::now();

        let wide = to_wide_null(&self.queue_name);
        let handle = unsafe { OpenFileMappingW(FILE_MAP_READ.0, false, windows_core::PCWSTR(wide.as_ptr())) };
        let Ok(handle) = handle else {
            return false;
        };
        if handle.is_invalid() {
            return false;
        }

        let mapped = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0) };
        if mapped.Value.is_null() {
            unsafe {
                let _ = CloseHandle(handle);
            }
            return false;
        }

        self.handle = Some(handle);
        self.view = mapped.Value as *const u8;
        true
    }

    /// Copy the latest NV12 frame into `dst` if the producer is active and ready.
    pub fn try_read_nv12_into(&mut self, dst: &mut Vec<u8>) -> Option<(u32, u32)> {
        if !self.ensure_open() {
            return None;
        }

        let hdr = unsafe { &*(self.view as *const QueueHeader) };
        let state = hdr.state.load(Ordering::Acquire);
        if state == STATE_STOPPING || state == 0 {
            self.close_mapping();
            return None;
        }
        if state != STATE_READY {
            return None;
        }

        let cx = hdr.cx;
        let cy = hdr.cy;
        if cx == 0 || cy == 0 || !cx.is_multiple_of(2) || !cy.is_multiple_of(2) || cx > 3840 || cy > 2160
        {
            return None;
        }

        let read_idx = hdr.read_idx.load(Ordering::Acquire);
        let slot = (read_idx as usize) % NUM_SLOTS;
        let offset = hdr.offsets[slot] as usize;
        if offset < std::mem::size_of::<QueueHeader>() {
            return None;
        }

        let nv12_len = (cx as usize) * (cy as usize) * 3 / 2;
        if dst.len() != nv12_len {
            dst.resize(nv12_len, 0);
        }

        unsafe {
            let src = self.view.add(offset + FRAME_HEADER_SIZE);
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), nv12_len);
        }

        // Re-check state in case the producer began shutting down mid-copy.
        if hdr.state.load(Ordering::Acquire) == STATE_STOPPING {
            self.close_mapping();
            return None;
        }

        Some((cx, cy))
    }
}

impl Drop for SharedMemReader {
    fn drop(&mut self) {
        self.close_mapping();
    }
}

/// Generate a crisp dark-slate & emerald-framed standby NV12 frame when CamGuard isn't streaming yet.
pub fn generate_standby_nv12(width: usize, height: usize) -> Vec<u8> {
    let y_len = width * height;
    let uv_len = y_len / 2;
    let mut nv12 = vec![0u8; y_len + uv_len];
    let (y_plane, uv_plane) = nv12.split_at_mut(y_len);

    // Dark slate #11161D -> Y ~ 27, U ~ 132, V ~ 125
    y_plane.fill(27);
    for uv in uv_plane.chunks_exact_mut(2) {
        uv[0] = 132;
        uv[1] = 125;
    }

    // Centered emerald frame border (#10B981 -> Y ~ 136, U ~ 115, V ~ 51)
    let x0 = width / 4;
    let x1 = (width * 3) / 4;
    let y0 = height / 4;
    let y1 = (height * 3) / 4;
    let border = 4usize;

    for y in y0..y1 {
        let on_horiz = y < y0 + border || y >= y1.saturating_sub(border);
        for x in x0..x1 {
            let on_vert = x < x0 + border || x >= x1.saturating_sub(border);
            let cx = (x as isize) - (width as isize / 2);
            let cy = (y as isize) - (height as isize / 2);
            let r2 = cx * cx + cy * cy;
            let on_ring = r2 >= 18 * 18 && r2 <= 24 * 24;
            if on_horiz || on_vert || on_ring {
                y_plane[y * width + x] = 136;
                let uv_idx = (y / 2) * width + (x & !1);
                uv_plane[uv_idx] = 115;
                uv_plane[uv_idx + 1] = 51;
            }
        }
    }

    nv12
}

/// Write an NV12 source frame into the negotiated DirectShow sample buffer, scaling if sizes differ.
pub fn write_nv12_to_output(
    src_nv12: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    target: NegotiatedFormat,
) {
    let dst_w = target.width as usize;
    let dst_h = target.height as usize;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    let expected_src = src_w * src_h * 3 / 2;
    let expected_dst = target.frame_size_bytes();
    if src_nv12.len() < expected_src || dst.len() < expected_dst {
        return;
    }

    if src_w == dst_w && src_h == dst_h && target.format == OutputPixelFormat::Nv12 {
        dst[..expected_dst].copy_from_slice(&src_nv12[..expected_dst]);
        return;
    }

    let src_y = &src_nv12[..src_w * src_h];
    let src_uv = &src_nv12[src_w * src_h..expected_src];

    match target.format {
        OutputPixelFormat::Nv12 => {
            let (dst_y, dst_uv) = dst[..expected_dst].split_at_mut(dst_w * dst_h);
            for dy in 0..dst_h {
                let sy = (dy * src_h) / dst_h;
                let srow = &src_y[sy * src_w..(sy + 1) * src_w];
                let drow = &mut dst_y[dy * dst_w..(dy + 1) * dst_w];
                for dx in 0..dst_w {
                    let sx = (dx * src_w) / dst_w;
                    drow[dx] = srow[sx];
                }
            }
            for by in 0..(dst_h / 2) {
                let sy_uv = (by * (src_h / 2)) / (dst_h / 2);
                let srow = &src_uv[sy_uv * src_w..(sy_uv + 1) * src_w];
                let drow = &mut dst_uv[by * dst_w..(by + 1) * dst_w];
                for bx in 0..(dst_w / 2) {
                    let sx_uv = ((bx * (src_w / 2)) / (dst_w / 2)) * 2;
                    drow[bx * 2] = srow[sx_uv];
                    drow[bx * 2 + 1] = srow[sx_uv + 1];
                }
            }
        }
        OutputPixelFormat::Yuy2 => {
            let same_dims = src_w == dst_w && src_h == dst_h;
            for dy in 0..dst_h {
                let sy = if same_dims { dy } else { (dy * src_h) / dst_h };
                let y_row = &src_y[sy * src_w..(sy + 1) * src_w];
                let uv_row = &src_uv[(sy / 2) * src_w..((sy / 2) + 1) * src_w];
                let out_row = &mut dst[dy * dst_w * 2..(dy + 1) * dst_w * 2];

                for bx in 0..(dst_w / 2) {
                    let dx0 = bx * 2;
                    let sx0 = if same_dims { dx0 } else { (dx0 * src_w) / dst_w };
                    let sx1 = if same_dims {
                        dx0 + 1
                    } else {
                        ((dx0 + 1) * src_w) / dst_w
                    };
                    let uv_idx = sx0 & !1;
                    let o = bx * 4;
                    out_row[o] = y_row[sx0];
                    out_row[o + 1] = uv_row[uv_idx];
                    out_row[o + 2] = y_row[sx1];
                    out_row[o + 3] = uv_row[uv_idx + 1];
                }
            }
        }
        OutputPixelFormat::Rgb32 => {
            let same_dims = src_w == dst_w && src_h == dst_h;
            for dy in 0..dst_h {
                let dst_row_idx = if target.top_down { dy } else { dst_h - 1 - dy };
                let sy = if same_dims { dy } else { (dy * src_h) / dst_h };
                let y_row = &src_y[sy * src_w..(sy + 1) * src_w];
                let uv_row = &src_uv[(sy / 2) * src_w..((sy / 2) + 1) * src_w];
                let out_row = &mut dst[dst_row_idx * dst_w * 4..(dst_row_idx + 1) * dst_w * 4];

                for dx in 0..dst_w {
                    let sx = if same_dims { dx } else { (dx * src_w) / dst_w };
                    let uv_idx = sx & !1;
                    let (b, g, r) =
                        yuv_bt601_to_bgr(y_row[sx], uv_row[uv_idx], uv_row[uv_idx + 1]);
                    let o = dx * 4;
                    out_row[o] = b;
                    out_row[o + 1] = g;
                    out_row[o + 2] = r;
                    out_row[o + 3] = 255;
                }
            }
        }
    }
}

#[inline]
fn yuv_bt601_to_bgr(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let c = (y as i32) - 16;
    let d = (u as i32) - 128;
    let e = (v as i32) - 128;
    let r = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255) as u8;
    let g = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
    let b = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255) as u8;
    (b, g, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid_nv12(w: usize, h: usize, y: u8, u: u8, v: u8) -> Vec<u8> {
        let mut buf = vec![y; w * h + (w * h) / 2];
        for uv in buf[w * h..].chunks_exact_mut(2) {
            uv[0] = u;
            uv[1] = v;
        }
        buf
    }

    #[test]
    fn queue_header_matches_80_byte_abi() {
        assert_eq!(std::mem::size_of::<QueueHeader>(), 80);
        assert_eq!(std::mem::offset_of!(QueueHeader, offsets), 12);
        assert_eq!(std::mem::offset_of!(QueueHeader, interval), 40);
    }

    #[test]
    fn converts_nv12_to_yuy2_and_rgb32_white_and_black() {
        let white_nv12 = make_solid_nv12(4, 4, 235, 128, 128);

        let yuy2_fmt = NegotiatedFormat {
            format: OutputPixelFormat::Yuy2,
            width: 4,
            height: 4,
            top_down: false,
            avg_time_per_frame: 333_333,
        };
        let mut yuy2 = vec![0u8; yuy2_fmt.frame_size_bytes()];
        write_nv12_to_output(&white_nv12, 4, 4, &mut yuy2, yuy2_fmt);
        assert!(yuy2.chunks_exact(4).all(|c| c == [235, 128, 235, 128]));

        let rgb32_fmt = NegotiatedFormat {
            format: OutputPixelFormat::Rgb32,
            width: 4,
            height: 4,
            top_down: false,
            avg_time_per_frame: 333_333,
        };
        let mut rgb32 = vec![0u8; rgb32_fmt.frame_size_bytes()];
        write_nv12_to_output(&white_nv12, 4, 4, &mut rgb32, rgb32_fmt);
        assert!(rgb32.chunks_exact(4).all(|c| c == [255, 255, 255, 255]));

        let black_nv12 = make_solid_nv12(4, 4, 16, 128, 128);
        write_nv12_to_output(&black_nv12, 4, 4, &mut rgb32, rgb32_fmt);
        assert!(rgb32.chunks_exact(4).all(|c| c == [0, 0, 0, 255]));
    }

    #[test]
    fn rgb32_respects_bottom_up_vs_top_down_orientation() {
        // Top row black (Y=16), bottom row white (Y=235) in 2x2 NV12.
        let mut src = vec![16u8; 4 + 2];
        src[2] = 235;
        src[3] = 235;
        src[4] = 128;
        src[5] = 128;

        let bottom_up = NegotiatedFormat {
            format: OutputPixelFormat::Rgb32,
            width: 2,
            height: 2,
            top_down: false,
            avg_time_per_frame: 333_333,
        };
        let mut dst = vec![0u8; 2 * 2 * 4];
        write_nv12_to_output(&src, 2, 2, &mut dst, bottom_up);
        // Bottom-up places source bottom row (white) at buffer offset 0.
        assert_eq!(&dst[0..4], &[255, 255, 255, 255]);
        assert_eq!(&dst[8..12], &[0, 0, 0, 255]);

        let top_down = NegotiatedFormat {
            top_down: true,
            ..bottom_up
        };
        write_nv12_to_output(&src, 2, 2, &mut dst, top_down);
        assert_eq!(&dst[0..4], &[0, 0, 0, 255]);
        assert_eq!(&dst[8..12], &[255, 255, 255, 255]);
    }

    #[test]
    fn scales_mismatched_nv12_dimensions_safely() {
        let src = make_solid_nv12(4, 4, 200, 110, 140);
        let target = NegotiatedFormat {
            format: OutputPixelFormat::Nv12,
            width: 8,
            height: 6,
            top_down: false,
            avg_time_per_frame: 333_333,
        };
        let mut dst = vec![0u8; target.frame_size_bytes()];
        write_nv12_to_output(&src, 4, 4, &mut dst, target);
        assert!(dst[..48].iter().all(|&y| y == 200));
        assert!(dst[48..].chunks_exact(2).all(|uv| uv == [110, 140]));
    }
}
