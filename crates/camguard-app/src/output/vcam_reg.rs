use std::path::{Path, PathBuf};
use std::ptr::null_mut;

use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject, INFINITE};
use windows_sys::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};
use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;

const DLL_NAME: &str = "camguard_vcam.dll";

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Locate `camguard_vcam.dll` next to the running executable or in the working directory.
pub fn find_vcam_dll() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(DLL_NAME);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let cwd_candidate = PathBuf::from(DLL_NAME);
    if cwd_candidate.is_file() {
        return Some(cwd_candidate);
    }
    None
}

pub fn install_vcam_elevated(dll_path: &Path) -> Result<(), String> {
    let abs = std::fs::canonicalize(dll_path).unwrap_or_else(|_| dll_path.to_path_buf());
    let params = format!("/s \"{}\"", abs.display());
    run_regsvr32_elevated(&params)
}

pub fn uninstall_vcam_elevated(dll_path: &Path) -> Result<(), String> {
    let abs = std::fs::canonicalize(dll_path).unwrap_or_else(|_| dll_path.to_path_buf());
    let params = format!("/u /s \"{}\"", abs.display());
    run_regsvr32_elevated(&params)
}

fn run_regsvr32_elevated(params: &str) -> Result<(), String> {
    let verb = to_wide_null("runas");
    let file = to_wide_null("regsvr32.exe");
    let wide_params = to_wide_null(params);

    let mut sei = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS,
        hwnd: null_mut(),
        lpVerb: verb.as_ptr(),
        lpFile: file.as_ptr(),
        lpParameters: wide_params.as_ptr(),
        lpDirectory: null_mut(),
        nShow: SW_HIDE,
        hInstApp: null_mut(),
        lpIDList: null_mut(),
        lpClass: null_mut(),
        hkeyClass: null_mut(),
        dwHotKey: 0,
        Anonymous: unsafe { std::mem::zeroed() },
        hProcess: null_mut(),
    };

    let ok = unsafe { ShellExecuteExW(&mut sei) };
    if ok == 0 {
        return Err(format!(
            "Elevation cancelled or failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    if sei.hProcess.is_null() {
        return Err("regsvr32 process handle was null".to_owned());
    }

    unsafe {
        WaitForSingleObject(sei.hProcess, INFINITE);
    }
    let mut exit_code: u32 = 1;
    let got_code = unsafe { GetExitCodeProcess(sei.hProcess, &mut exit_code) };
    unsafe {
        CloseHandle(sei.hProcess);
    }

    if got_code == 0 {
        return Err("Failed to read regsvr32 exit code".to_owned());
    }
    if exit_code != 0 {
        return Err(format!("regsvr32 exited with code {exit_code}"));
    }
    Ok(())
}
