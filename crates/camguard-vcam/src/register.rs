use std::sync::atomic::Ordering;

use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, HMODULE, S_FALSE, S_OK};
use windows::Win32::Media::DirectShow::{
    IFilterMapper2, REGFILTER2, REGFILTER2_0, REGFILTER2_0_1, REGFILTERPINS2, REGPINTYPES,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CLASSES_ROOT,
    KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
};
use windows_core::{GUID, PCWSTR, Result};

use crate::guids::{
    to_wide_null, CLSID_FILTER_MAPPER2, CLSID_VIDEO_INPUT_DEVICE_CATEGORY, MEDIASUBTYPE_NV12,
    MEDIASUBTYPE_RGB32, MEDIASUBTYPE_YUY2, MEDIATYPE_VIDEO, MERIT_DO_NOT_USE, PIN_CATEGORY_CAPTURE,
    REG_PINFLAG_B_OUTPUT,
};
use crate::{CAMGUARD_FRIENDLY_NAME, CLSID_CAMGUARD_VCAM, DLL_HINSTANCE};

fn format_guid_braced(g: &GUID) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

fn reg_set_sz(hkey: HKEY, name: Option<&str>, value: &str) -> Result<()> {
    let wide_val = to_wide_null(value);
    let byte_slice = unsafe {
        std::slice::from_raw_parts(wide_val.as_ptr() as *const u8, wide_val.len() * 2)
    };
    let wide_name = name.map(to_wide_null);
    let name_ptr = match &wide_name {
        Some(w) => PCWSTR(w.as_ptr()),
        None => PCWSTR::null(),
    };
    let status = unsafe { RegSetValueExW(hkey, name_ptr, Some(0), REG_SZ, Some(byte_slice)) };
    status.ok()
}

fn current_dll_path() -> Result<String> {
    let raw_hmod = DLL_HINSTANCE.load(Ordering::Acquire);
    let hmod = if raw_hmod == 0 {
        None
    } else {
        Some(HMODULE(raw_hmod as *mut _))
    };
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(hmod, &mut buf) } as usize;
    if len == 0 {
        return Err(windows_core::Error::from_win32());
    }
    Ok(String::from_utf16_lossy(&buf[..len]))
}

pub fn register_server() -> Result<()> {
    let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let should_uninit = com_hr == S_OK || com_hr == S_FALSE;

    let res = (|| -> Result<()> {
        let dll_path = current_dll_path()?;
        let clsid_str = format_guid_braced(&CLSID_CAMGUARD_VCAM);
        let clsid_subkey = to_wide_null(&format!("CLSID\\{clsid_str}"));
        let inproc_subkey = to_wide_null(&format!("CLSID\\{clsid_str}\\InprocServer32"));

        let mut h_clsid = HKEY::default();
        let status = unsafe {
            RegCreateKeyExW(
                HKEY_CLASSES_ROOT,
                PCWSTR(clsid_subkey.as_ptr()),
                Some(0),
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut h_clsid,
                None,
            )
        };
        status.ok()?;
        let r1 = reg_set_sz(h_clsid, None, CAMGUARD_FRIENDLY_NAME);
        unsafe {
            let _ = RegCloseKey(h_clsid);
        }
        r1?;

        let mut h_inproc = HKEY::default();
        let status2 = unsafe {
            RegCreateKeyExW(
                HKEY_CLASSES_ROOT,
                PCWSTR(inproc_subkey.as_ptr()),
                Some(0),
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut h_inproc,
                None,
            )
        };
        status2.ok()?;
        let r2 = reg_set_sz(h_inproc, None, &dll_path)
            .and_then(|()| reg_set_sz(h_inproc, Some("ThreadingModel"), "Both"));
        unsafe {
            let _ = RegCloseKey(h_inproc);
        }
        r2?;

        let mapper: IFilterMapper2 =
            unsafe { CoCreateInstance(&CLSID_FILTER_MAPPER2, None, CLSCTX_INPROC_SERVER)? };

        let pin_types = [
            REGPINTYPES {
                clsMajorType: &MEDIATYPE_VIDEO,
                clsMinorType: &MEDIASUBTYPE_NV12,
            },
            REGPINTYPES {
                clsMajorType: &MEDIATYPE_VIDEO,
                clsMinorType: &MEDIASUBTYPE_YUY2,
            },
            REGPINTYPES {
                clsMajorType: &MEDIATYPE_VIDEO,
                clsMinorType: &MEDIASUBTYPE_RGB32,
            },
        ];

        let pin = REGFILTERPINS2 {
            dwFlags: REG_PINFLAG_B_OUTPUT,
            cInstances: 1,
            nMediaTypes: pin_types.len() as u32,
            lpMediaType: pin_types.as_ptr(),
            nMediums: 0,
            lpMedium: std::ptr::null(),
            clsPinCategory: &PIN_CATEGORY_CAPTURE,
        };

        let rf2 = REGFILTER2 {
            dwVersion: 2,
            dwMerit: MERIT_DO_NOT_USE,
            Anonymous: REGFILTER2_0 {
                Anonymous2: REGFILTER2_0_1 {
                    cPins2: 1,
                    rgPins2: &pin,
                },
            },
        };

        let name_wide = to_wide_null(CAMGUARD_FRIENDLY_NAME);
        unsafe {
            mapper.RegisterFilter(
                &CLSID_CAMGUARD_VCAM,
                PCWSTR(name_wide.as_ptr()),
                None,
                &CLSID_VIDEO_INPUT_DEVICE_CATEGORY,
                PCWSTR(name_wide.as_ptr()),
                &rf2,
            )?;
        }

        Ok(())
    })();

    if should_uninit {
        unsafe { CoUninitialize() };
    }
    res
}

pub fn unregister_server() -> Result<()> {
    let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let should_uninit = com_hr == S_OK || com_hr == S_FALSE;

    let res = (|| -> Result<()> {
        if let Ok(mapper) =
            unsafe { CoCreateInstance::<_, IFilterMapper2>(&CLSID_FILTER_MAPPER2, None, CLSCTX_INPROC_SERVER) }
        {
            let name_wide = to_wide_null(CAMGUARD_FRIENDLY_NAME);
            let _ = unsafe {
                mapper.UnregisterFilter(
                    &CLSID_VIDEO_INPUT_DEVICE_CATEGORY,
                    PCWSTR(name_wide.as_ptr()),
                    &CLSID_CAMGUARD_VCAM,
                )
            };
        }

        let clsid_str = format_guid_braced(&CLSID_CAMGUARD_VCAM);
        let clsid_subkey = to_wide_null(&format!("CLSID\\{clsid_str}"));
        let status = unsafe { RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(clsid_subkey.as_ptr())) };
        if status != ERROR_FILE_NOT_FOUND {
            status.ok()?;
        }
        Ok(())
    })();

    if should_uninit {
        unsafe { CoUninitialize() };
    }
    res
}
