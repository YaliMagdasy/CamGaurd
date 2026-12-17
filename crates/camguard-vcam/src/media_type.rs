use std::mem::{ManuallyDrop, size_of};

use windows::Win32::Foundation::{E_OUTOFMEMORY, FALSE, RECT, SIZE, TRUE};
use windows::Win32::Graphics::Gdi::{BI_RGB, BITMAPINFOHEADER};
use windows::Win32::Media::DirectShow::VIDEO_STREAM_CONFIG_CAPS;
use windows::Win32::Media::MediaFoundation::{AM_MEDIA_TYPE, VIDEOINFOHEADER};
use windows::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree};
use windows_core::{GUID, Result};

use crate::guids::{
    FORMAT_VIDEOINFO, MEDIASUBTYPE_NV12, MEDIASUBTYPE_RGB32, MEDIASUBTYPE_YUY2, MEDIATYPE_VIDEO,
};

pub const DEFAULT_WIDTH: u32 = 1280;
pub const DEFAULT_HEIGHT: u32 = 720;
pub const DEFAULT_INTERVAL_100NS: i64 = 333_333; // ~30 FPS
pub const MIN_INTERVAL_100NS: i64 = 166_666; // 60 FPS
pub const MAX_INTERVAL_100NS: i64 = 1_000_000; // 10 FPS

/// Supported uncompressed output pixel formats exposed by the virtual camera pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputPixelFormat {
    Nv12,
    Yuy2,
    Rgb32,
}

impl OutputPixelFormat {
    pub fn subtype_guid(self) -> GUID {
        match self {
            OutputPixelFormat::Nv12 => MEDIASUBTYPE_NV12,
            OutputPixelFormat::Yuy2 => MEDIASUBTYPE_YUY2,
            OutputPixelFormat::Rgb32 => MEDIASUBTYPE_RGB32,
        }
    }

    pub fn from_subtype_guid(guid: &GUID) -> Option<Self> {
        if *guid == MEDIASUBTYPE_NV12 {
            Some(OutputPixelFormat::Nv12)
        } else if *guid == MEDIASUBTYPE_YUY2 {
            Some(OutputPixelFormat::Yuy2)
        } else if *guid == MEDIASUBTYPE_RGB32 {
            Some(OutputPixelFormat::Rgb32)
        } else {
            None
        }
    }

    pub fn bit_count(self) -> u16 {
        match self {
            OutputPixelFormat::Nv12 => 12,
            OutputPixelFormat::Yuy2 => 16,
            OutputPixelFormat::Rgb32 => 32,
        }
    }

    pub fn compression(self) -> u32 {
        match self {
            OutputPixelFormat::Nv12 => u32::from_le_bytes(*b"NV12"),
            OutputPixelFormat::Yuy2 => u32::from_le_bytes(*b"YUY2"),
            OutputPixelFormat::Rgb32 => BI_RGB.0,
        }
    }

    pub fn frame_size_bytes(self, width: u32, height: u32) -> usize {
        let pixels = (width as usize) * (height as usize);
        match self {
            OutputPixelFormat::Nv12 => pixels * 3 / 2,
            OutputPixelFormat::Yuy2 => pixels * 2,
            OutputPixelFormat::Rgb32 => pixels * 4,
        }
    }
}

/// Active or candidate media format on the DirectShow output pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegotiatedFormat {
    pub format: OutputPixelFormat,
    pub width: u32,
    pub height: u32,
    pub top_down: bool,
    pub avg_time_per_frame: i64,
}

impl Default for NegotiatedFormat {
    fn default() -> Self {
        Self {
            format: OutputPixelFormat::Nv12,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            top_down: false,
            avg_time_per_frame: DEFAULT_INTERVAL_100NS,
        }
    }
}

impl NegotiatedFormat {
    pub fn frame_size_bytes(self) -> usize {
        self.format.frame_size_bytes(self.width, self.height)
    }

    pub fn to_video_info_header(self) -> VIDEOINFOHEADER {
        let size_image = self.frame_size_bytes() as u32;
        let fps = (10_000_000i64 / self.avg_time_per_frame.max(1)).max(1) as u32;
        let bi_height = if self.format == OutputPixelFormat::Rgb32 && self.top_down {
            -(self.height as i32)
        } else {
            self.height as i32
        };

        VIDEOINFOHEADER {
            rcSource: RECT {
                left: 0,
                top: 0,
                right: self.width as i32,
                bottom: self.height as i32,
            },
            rcTarget: RECT {
                left: 0,
                top: 0,
                right: self.width as i32,
                bottom: self.height as i32,
            },
            dwBitRate: size_image.saturating_mul(8).saturating_mul(fps),
            dwBitErrorRate: 0,
            AvgTimePerFrame: self.avg_time_per_frame,
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: self.width as i32,
                biHeight: bi_height,
                biPlanes: 1,
                biBitCount: self.format.bit_count(),
                biCompression: self.format.compression(),
                biSizeImage: size_image,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
        }
    }
}

pub const SUPPORTED_FORMATS: [NegotiatedFormat; 3] = [
    NegotiatedFormat {
        format: OutputPixelFormat::Nv12,
        width: DEFAULT_WIDTH,
        height: DEFAULT_HEIGHT,
        top_down: false,
        avg_time_per_frame: DEFAULT_INTERVAL_100NS,
    },
    NegotiatedFormat {
        format: OutputPixelFormat::Yuy2,
        width: DEFAULT_WIDTH,
        height: DEFAULT_HEIGHT,
        top_down: false,
        avg_time_per_frame: DEFAULT_INTERVAL_100NS,
    },
    NegotiatedFormat {
        format: OutputPixelFormat::Rgb32,
        width: DEFAULT_WIDTH,
        height: DEFAULT_HEIGHT,
        top_down: false,
        avg_time_per_frame: DEFAULT_INTERVAL_100NS,
    },
];

/// Write `fmt` into an existing `AM_MEDIA_TYPE` struct, allocating `pbFormat` via `CoTaskMemAlloc`.
pub unsafe fn write_media_type_into(dst: *mut AM_MEDIA_TYPE, fmt: NegotiatedFormat) -> Result<()> {
    let pb = unsafe { CoTaskMemAlloc(size_of::<VIDEOINFOHEADER>()) as *mut VIDEOINFOHEADER };
    if pb.is_null() {
        return Err(E_OUTOFMEMORY.into());
    }
    unsafe {
        *pb = fmt.to_video_info_header();
        *dst = AM_MEDIA_TYPE {
            majortype: MEDIATYPE_VIDEO,
            subtype: fmt.format.subtype_guid(),
            bFixedSizeSamples: TRUE,
            bTemporalCompression: FALSE,
            lSampleSize: fmt.frame_size_bytes() as u32,
            formattype: FORMAT_VIDEOINFO,
            pUnk: ManuallyDrop::new(None),
            cbFormat: size_of::<VIDEOINFOHEADER>() as u32,
            pbFormat: pb.cast(),
        };
    }
    Ok(())
}

/// Allocate both `AM_MEDIA_TYPE` and its `VIDEOINFOHEADER` via `CoTaskMemAlloc`.
pub fn alloc_media_type(fmt: NegotiatedFormat) -> Result<*mut AM_MEDIA_TYPE> {
    let pmt = unsafe { CoTaskMemAlloc(size_of::<AM_MEDIA_TYPE>()) as *mut AM_MEDIA_TYPE };
    if pmt.is_null() {
        return Err(E_OUTOFMEMORY.into());
    }
    if let Err(err) = unsafe { write_media_type_into(pmt, fmt) } {
        unsafe {
            CoTaskMemFree(Some(pmt.cast()));
        }
        return Err(err);
    }
    Ok(pmt)
}

/// Free a COM-allocated `AM_MEDIA_TYPE` and its `pbFormat`.
#[allow(dead_code)]
pub unsafe fn free_media_type(pmt: *mut AM_MEDIA_TYPE) {
    if pmt.is_null() {
        return;
    }
    unsafe {
        if !(*pmt).pbFormat.is_null() {
            CoTaskMemFree(Some((*pmt).pbFormat.cast()));
        }
        ManuallyDrop::drop(&mut (*pmt).pUnk);
        CoTaskMemFree(Some(pmt.cast()));
    }
}

/// Validate a caller-supplied `AM_MEDIA_TYPE` and extract the negotiated format if supported.
pub unsafe fn parse_accepted_media_type(pmt: *const AM_MEDIA_TYPE) -> Option<NegotiatedFormat> {
    if pmt.is_null() {
        return None;
    }
    let mt = unsafe { &*pmt };
    if mt.majortype != MEDIATYPE_VIDEO || mt.formattype != FORMAT_VIDEOINFO {
        return None;
    }
    let format = OutputPixelFormat::from_subtype_guid(&mt.subtype)?;
    if mt.pbFormat.is_null() || (mt.cbFormat as usize) < size_of::<VIDEOINFOHEADER>() {
        return None;
    }

    let vih = unsafe { &*(mt.pbFormat as *const VIDEOINFOHEADER) };
    let w = vih.bmiHeader.biWidth;
    let raw_h = vih.bmiHeader.biHeight;
    if w <= 0 || raw_h == 0 {
        return None;
    }
    let top_down = raw_h < 0;
    let h = raw_h.unsigned_abs();
    let w = w as u32;
    if w > 3840 || h > 2160 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return None;
    }
    if top_down && format != OutputPixelFormat::Rgb32 {
        return None;
    }

    let avg_time = if vih.AvgTimePerFrame <= 0 {
        DEFAULT_INTERVAL_100NS
    } else {
        vih.AvgTimePerFrame
            .clamp(MIN_INTERVAL_100NS, MAX_INTERVAL_100NS)
    };

    Some(NegotiatedFormat {
        format,
        width: w,
        height: h,
        top_down,
        avg_time_per_frame: avg_time,
    })
}

pub unsafe fn fill_video_stream_config_caps(
    fmt: NegotiatedFormat,
    out: *mut VIDEO_STREAM_CONFIG_CAPS,
) {
    if out.is_null() {
        return;
    }
    let sz = SIZE {
        cx: fmt.width as i32,
        cy: fmt.height as i32,
    };
    let frame_bits = (fmt.frame_size_bytes() * 8) as i64;
    let min_bps = ((frame_bits * 10_000_000) / MAX_INTERVAL_100NS) as i32;
    let max_bps = ((frame_bits * 10_000_000) / MIN_INTERVAL_100NS).min(i32::MAX as i64) as i32;

    unsafe {
        *out = VIDEO_STREAM_CONFIG_CAPS {
            guid: FORMAT_VIDEOINFO,
            VideoStandard: 0,
            InputSize: sz,
            MinCroppingSize: sz,
            MaxCroppingSize: sz,
            CropGranularityX: 1,
            CropGranularityY: 1,
            CropAlignX: 1,
            CropAlignY: 1,
            MinOutputSize: sz,
            MaxOutputSize: sz,
            OutputGranularityX: 1,
            OutputGranularityY: 1,
            StretchTapsX: 0,
            StretchTapsY: 0,
            ShrinkTapsX: 0,
            ShrinkTapsY: 0,
            MinFrameInterval: MIN_INTERVAL_100NS,
            MaxFrameInterval: MAX_INTERVAL_100NS,
            MinBitsPerSecond: min_bps,
            MaxBitsPerSecond: max_bps,
        };
    }
}
