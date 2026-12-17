use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{fence, AtomicU32, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_SUCCESS, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
    FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
};
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegOpenKeyExW, HKEY, HKEY_CLASSES_ROOT, KEY_READ,
};

use camguard_core::color;

use crate::output::{SinkError, VirtualCamSink};

const OBS_QUEUE_NAME: &str = "OBSVirtualCamVideo";
const OBS_VCAM_CLSID_SUBKEY: &str = "CLSID\\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}";

const FRAME_HEADER_SIZE: usize = 32;
const ALIGN: usize = 32;
const NUM_SLOTS: usize = 3;

const STATE_STARTING: u32 = 1;
const STATE_READY: u32 = 2;
const STATE_STOPPING: u32 = 3;

/// Exact C-ABI header matching `obs-studio/plugins/win-dshow/shared-memory-queue.c`.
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

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
}

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Check whether OBS Virtual Camera's DirectShow filter CLSID is registered on Windows.
pub fn is_obs_vcam_registered() -> bool {
    let subkey = to_wide_null(OBS_VCAM_CLSID_SUBKEY);
    let mut key: HKEY = null_mut();
    let status = unsafe { RegOpenKeyExW(HKEY_CLASSES_ROOT, subkey.as_ptr(), 0, KEY_READ, &mut key) };
    if status == ERROR_SUCCESS {
        unsafe {
            RegCloseKey(key);
        }
        true
    } else {
        false
    }
}

/// Native Windows virtual camera sink writing NV12 frames into OBS Studio's shared-memory queue.
pub struct ObsVirtualCamSink {
    handle: HANDLE,
    view: *mut c_void,
    offsets: [usize; NUM_SLOTS],
    width: u32,
    height: u32,
}

unsafe impl Send for ObsVirtualCamSink {}

impl ObsVirtualCamSink {
    pub fn open(width: u32, height: u32, fps: u32) -> Result<Self, SinkError> {
        Self::open_named(OBS_QUEUE_NAME, width, height, fps, true)
    }

    pub fn open_named(
        name: &str,
        width: u32,
        height: u32,
        fps: u32,
        check_driver: bool,
    ) -> Result<Self, SinkError> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(SinkError::InvalidDimensions(format!(
                "OBS NV12 queue requires non-zero even dimensions, got {width}x{height}"
            )));
        }

        if check_driver && !is_obs_vcam_registered() {
            return Err(SinkError::DriverNotInstalled(
                "OBS Virtual Camera CLSID not found in registry".to_owned(),
            ));
        }

        let wide_name = to_wide_null(name);
        let existing = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide_name.as_ptr()) };
        if !existing.is_null() {
            unsafe {
                CloseHandle(existing);
            }
            return Err(SinkError::AlreadyInUse(format!(
                "Shared memory mapping '{name}' is already open"
            )));
        }

        let frame_size = (width as usize) * (height as usize) * 3 / 2;
        let mut cursor = align_up(std::mem::size_of::<QueueHeader>(), ALIGN);
        let mut offsets = [0usize; NUM_SLOTS];
        for slot in &mut offsets {
            *slot = cursor;
            cursor = align_up(cursor + frame_size + FRAME_HEADER_SIZE, ALIGN);
        }
        let total_size = u32::try_from(cursor).map_err(|_| {
            SinkError::InvalidDimensions(format!("frame buffer size {cursor} exceeds 32-bit map"))
        })?;

        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null(),
                PAGE_READWRITE,
                0,
                total_size,
                wide_name.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(SinkError::Io(format!(
                "CreateFileMappingW('{name}') failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        let mapped = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, 0) };
        if mapped.Value.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(SinkError::Io(format!("MapViewOfFile failed: {err}")));
        }

        let view = mapped.Value;
        unsafe {
            std::ptr::write_bytes(view as *mut u8, 0, std::mem::size_of::<QueueHeader>());
            let header = &mut *(view as *mut QueueHeader);
            header.state.store(STATE_STARTING, Ordering::Relaxed);
            header.offsets = [offsets[0] as u32, offsets[1] as u32, offsets[2] as u32];
            header.queue_type = 0; // SHARED_QUEUE_TYPE_VIDEO
            header.cx = width;
            header.cy = height;
            header.interval = 10_000_000u64 / u64::from(fps.max(1));
        }

        Ok(Self {
            handle,
            view,
            offsets,
            width,
            height,
        })
    }
}

impl Drop for ObsVirtualCamSink {
    fn drop(&mut self) {
        unsafe {
            let header = &*(self.view as *const QueueHeader);
            header.state.store(STATE_STOPPING, Ordering::Release);
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view });
            CloseHandle(self.handle);
        }
    }
}

impl VirtualCamSink for ObsVirtualCamSink {
    fn name(&self) -> &str {
        "OBS Virtual Camera"
    }

    fn is_connected(&self) -> bool {
        true
    }

    fn write_frame_rgb(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        timestamp_ns: u64,
    ) -> Result<(), SinkError> {
        if width != self.width || height != self.height {
            return Err(SinkError::InvalidDimensions(format!(
                "sink configured for {}x{}, received {width}x{height}",
                self.width, self.height
            )));
        }

        let w = width as usize;
        let h = height as usize;
        let y_len = w * h;
        let uv_len = y_len / 2;

        unsafe {
            let header = &*(self.view as *const QueueHeader);
            let inc = header.write_idx.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            let idx = (inc as usize) % NUM_SLOTS;
            let slot_base = (self.view as *mut u8).add(self.offsets[idx]);

            // Slot offset is 32-byte aligned, so u64 timestamp write is naturally aligned.
            std::ptr::write(slot_base as *mut u64, timestamp_ns);

            let y_dst = std::slice::from_raw_parts_mut(slot_base.add(FRAME_HEADER_SIZE), y_len);
            let uv_dst =
                std::slice::from_raw_parts_mut(slot_base.add(FRAME_HEADER_SIZE + y_len), uv_len);

            color::rgb24_to_nv12(rgb, w, h, y_dst, uv_dst)
                .map_err(|e| SinkError::InvalidDimensions(e.to_string()))?;

            fence(Ordering::Release);
            header.read_idx.store(inc, Ordering::Release);
            header.state.store(STATE_READY, Ordering::Release);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_header_matches_obs_c_abi() {
        assert_eq!(std::mem::size_of::<QueueHeader>(), 80);
        assert_eq!(std::mem::offset_of!(QueueHeader, offsets), 12);
        assert_eq!(std::mem::offset_of!(QueueHeader, interval), 40);
    }

    #[test]
    fn shared_memory_round_trip_nv12_white_frame() {
        let name = format!("Local\\CamGuardTestQueue_{}", std::process::id());
        let mut sink = ObsVirtualCamSink::open_named(&name, 4, 4, 30, false).unwrap();

        let white = vec![255u8; 4 * 4 * 3];
        sink.write_frame_rgb(&white, 4, 4, 123_456).unwrap();

        let wide = to_wide_null(&name);
        let reader_handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
        assert!(!reader_handle.is_null());

        let reader_view = unsafe { MapViewOfFile(reader_handle, FILE_MAP_READ, 0, 0, 0) };
        assert!(!reader_view.Value.is_null());

        unsafe {
            let hdr = &*(reader_view.Value as *const QueueHeader);
            assert_eq!(hdr.cx, 4);
            assert_eq!(hdr.cy, 4);
            assert_eq!(hdr.interval, 333_333);
            assert_eq!(hdr.write_idx.load(Ordering::Acquire), 1);
            assert_eq!(hdr.read_idx.load(Ordering::Acquire), 1);
            assert_eq!(hdr.state.load(Ordering::Acquire), STATE_READY);

            let slot_off = hdr.offsets[1] as usize;
            let slot_ptr = (reader_view.Value as *const u8).add(slot_off);
            let ts = std::ptr::read(slot_ptr as *const u64);
            assert_eq!(ts, 123_456);

            let y = std::slice::from_raw_parts(slot_ptr.add(FRAME_HEADER_SIZE), 16);
            let uv = std::slice::from_raw_parts(slot_ptr.add(FRAME_HEADER_SIZE + 16), 8);
            assert!(y.iter().all(|&b| b == 235));
            assert!(uv.iter().all(|&b| b == 128));

            UnmapViewOfFile(reader_view);
            CloseHandle(reader_handle);
        }

        drop(sink);

        let after_drop = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
        assert!(after_drop.is_null());
    }
}
