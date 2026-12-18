use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::color;

/// Pixel formats used across capture, processing, preview, and virtual-camera sinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb24,
    Rgba32,
    Nv12,
    Yuyv,
}

/// Metadata accompanying a captured video frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameMeta {
    pub width: u32,
    pub height: u32,
    pub sequence: u64,
    pub timestamp_ns: u64,
}

/// Pre-allocated RGB24 frame buffer reused across frames without per-frame heap allocations.
#[derive(Debug)]
pub struct PreallocatedFrame {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl PreallocatedFrame {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize) * (height as usize) * 3;
        Self {
            width,
            height,
            data: vec![0u8; len],
        }
    }

    /// Resize the backing buffer only when dimensions change.
    pub fn ensure_size(&mut self, width: u32, height: u32) {
        if self.width == width && self.height == height {
            return;
        }
        self.width = width;
        self.height = height;
        let needed = (width as usize) * (height as usize) * 3;
        if self.data.len() != needed {
            self.data.resize(needed, 0);
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

/// Reusable scratch buffer for localized ROI filtering in Phases 2-3.
#[derive(Debug)]
pub struct RoiScratchpad {
    buf: Vec<u8>,
}

impl RoiScratchpad {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0u8; capacity],
        }
    }

    /// Ensure the scratchpad has at least `len` bytes and return a mutable slice of length `len`.
    pub fn ensure_len(&mut self, len: usize) -> &mut [u8] {
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        &mut self.buf[..len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }
}

/// Latest UI preview image stored in RGBA32.
#[derive(Debug, Default)]
pub struct PreviewBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub sequence: u64,
}

/// Lock-free gated preview slot: Thread 1 publishes with `try_lock` only when UI preview is open.
#[derive(Debug)]
pub struct PreviewSlot {
    inner: Mutex<PreviewBuffer>,
    enabled: AtomicBool,
}

impl Default for PreviewSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewSlot {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(PreviewBuffer::default()),
            enabled: AtomicBool::new(false),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Publish an RGB24 frame for UI preview without ever blocking Thread 1.
    pub fn try_publish_from_rgb(&self, rgb: &[u8], src_w: u32, src_h: u32, seq: u64) {
        if !self.is_enabled() {
            return;
        }
        let Some(mut guard) = self.inner.try_lock() else {
            return;
        };

        let sw = src_w as usize;
        let sh = src_h as usize;
        if rgb.len() != sw * sh * 3 || sw == 0 || sh == 0 {
            return;
        }

        if src_w >= 640 && src_h >= 360 {
            let dst_w = (sw / 2) as u32;
            let dst_h = (sh / 2) as u32;
            let needed = (dst_w as usize) * (dst_h as usize) * 4;
            if guard.rgba.len() != needed {
                guard.rgba.resize(needed, 0);
            }
            guard.width = dst_w;
            guard.height = dst_h;
            color::rgb24_to_rgba32_half(rgb, sw, sh, &mut guard.rgba);
        } else {
            let needed = sw * sh * 4;
            if guard.rgba.len() != needed {
                guard.rgba.resize(needed, 0);
            }
            guard.width = src_w;
            guard.height = src_h;
            color::rgb24_to_rgba32(rgb, &mut guard.rgba);
        }
        guard.sequence = seq;
    }

    /// Read the preview buffer if a newer sequence than `last_seq` is available.
    pub fn read_if_newer<F, R>(&self, last_seq: u64, f: F) -> Option<R>
    where
        F: FnOnce(&PreviewBuffer) -> R,
    {
        let guard = self.inner.lock();
        if guard.sequence > last_seq && guard.width > 0 && guard.height > 0 {
            Some(f(&guard))
        } else {
            None
        }
    }
}
