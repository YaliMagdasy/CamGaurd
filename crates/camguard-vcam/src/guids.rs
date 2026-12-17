use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::System::Com::CoTaskMemAlloc;
use windows_core::{GUID, HRESULT, PWSTR, Result};

// DirectShow & KernelStreaming standard GUIDs
pub const CLSID_VIDEO_INPUT_DEVICE_CATEGORY: GUID =
    GUID::from_u128(0x860bb310_5d01_11d0_bd3b_00a0c911ce86);
pub const CLSID_FILTER_MAPPER2: GUID =
    GUID::from_u128(0xcda42200_bd88_11d0_bd4e_00a0c911ce86);
pub const CLSID_MEMORY_ALLOCATOR: GUID =
    GUID::from_u128(0x1e651cc0_b199_11d0_8212_00c04fc32c45);

pub const MEDIATYPE_VIDEO: GUID = GUID::from_u128(0x73646976_0000_0010_8000_00aa00389b71);
pub const MEDIASUBTYPE_NV12: GUID = GUID::from_u128(0x3231564e_0000_0010_8000_00aa00389b71);
pub const MEDIASUBTYPE_YUY2: GUID = GUID::from_u128(0x32595559_0000_0010_8000_00aa00389b71);
pub const MEDIASUBTYPE_RGB32: GUID = GUID::from_u128(0xe436eb7e_524f_11ce_9f53_0020af0ba770);
pub const FORMAT_VIDEOINFO: GUID = GUID::from_u128(0x05589f80_c356_11ce_bf01_00aa0055595a);

pub const AMPROPSETID_PIN: GUID = GUID::from_u128(0x9b00f101_1567_11d1_b3f1_00aa003761c5);
pub const PIN_CATEGORY_CAPTURE: GUID = GUID::from_u128(0xfb6c4281_0353_11d1_905f_0000c0cc16ba);

// Standard DirectShow & PropertySet HRESULT codes
pub const VFW_E_ALREADY_CONNECTED: HRESULT = HRESULT(0x8004_0204_u32 as i32);
pub const VFW_E_NOT_CONNECTED: HRESULT = HRESULT(0x8004_0209_u32 as i32);
pub const VFW_E_NO_MORE_ITEMS: HRESULT = HRESULT(0x8004_0221_u32 as i32);
pub const VFW_E_NOT_STOPPED: HRESULT = HRESULT(0x8004_0224_u32 as i32);
pub const VFW_E_TYPE_NOT_ACCEPTED: HRESULT = HRESULT(0x8004_022A_u32 as i32);
pub const E_PROP_ID_UNSUPPORTED: HRESULT = HRESULT(0x8007_0490_u32 as i32);
pub const E_PROP_SET_UNSUPPORTED: HRESULT = HRESULT(0x8007_0492_u32 as i32);

pub const AM_FILTER_MISC_FLAGS_IS_SOURCE: u32 = 2;
pub const KSPROPERTY_SUPPORT_GET: u32 = 1;
pub const REG_PINFLAG_B_OUTPUT: u32 = 0x0000_0008;
pub const MERIT_DO_NOT_USE: u32 = 0x0020_0000;

/// Encode a UTF-8 string into a null-terminated UTF-16 `Vec<u16>`.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Allocate a `CoTaskMemAlloc` NUL-terminated UTF-16 string for DirectShow COM getters.
pub fn alloc_wide_cotaskmem(s: &str) -> Result<PWSTR> {
    let wide = to_wide_null(s);
    let bytes = wide.len() * std::mem::size_of::<u16>();
    let ptr = unsafe { CoTaskMemAlloc(bytes) as *mut u16 };
    if ptr.is_null() {
        return Err(E_OUTOFMEMORY.into());
    }
    unsafe {
        std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
    }
    Ok(PWSTR(ptr))
}

/// Copy up to `dst.len() - 1` UTF-16 code units into a fixed buffer and NUL-terminate.
pub fn copy_wide_fixed(src: &str, dst: &mut [u16]) {
    if dst.is_empty() {
        return;
    }
    dst.fill(0);
    let max_units = dst.len() - 1;
    for (i, unit) in src.encode_utf16().take(max_units).enumerate() {
        dst[i] = unit;
    }
}
