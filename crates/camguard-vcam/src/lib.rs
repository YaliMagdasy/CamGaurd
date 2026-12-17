#![cfg_attr(not(target_os = "windows"), allow(dead_code))]

#[cfg(target_os = "windows")]
mod filter;
#[cfg(target_os = "windows")]
mod guids;
#[cfg(target_os = "windows")]
mod media_type;
#[cfg(target_os = "windows")]
mod register;
#[cfg(target_os = "windows")]
mod shm_reader;

#[cfg(target_os = "windows")]
mod win {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

    use windows::Win32::Foundation::{
        CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_POINTER, HMODULE, S_FALSE, S_OK, TRUE,
    };
    use windows::Win32::Media::DirectShow::IBaseFilter;
    use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
    use windows::Win32::System::LibraryLoader::DisableThreadLibraryCalls;
    use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
    use windows_core::{implement, BOOL, GUID, HRESULT, Interface, IUnknown, Ref, Result};

    use crate::{filter, register};

    pub const CLSID_CAMGUARD_VCAM: GUID =
        GUID::from_u128(0xc4a9d510_7b2e_4f8c_9e31_8a4b6c2d0f10);
    pub const CAMGUARD_QUEUE_NAME: &str = "CamGuardVirtualCamVideo";
    pub const CAMGUARD_FRIENDLY_NAME: &str = "CamGuard Virtual Camera";

    pub static DLL_HINSTANCE: AtomicIsize = AtomicIsize::new(0);
    pub static ACTIVE_OBJECTS: AtomicUsize = AtomicUsize::new(0);
    pub static SERVER_LOCKS: AtomicUsize = AtomicUsize::new(0);

    #[implement(IClassFactory)]
    struct CamGuardClassFactory;

    impl CamGuardClassFactory {
        fn new() -> Self {
            ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
            Self
        }
    }

    impl Drop for CamGuardClassFactory {
        fn drop(&mut self) {
            ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
        }
    }

    impl IClassFactory_Impl for CamGuardClassFactory_Impl {
        fn CreateInstance(
            &self,
            punkouter: Ref<'_, IUnknown>,
            riid: *const GUID,
            ppvobject: *mut *mut c_void,
        ) -> Result<()> {
            if ppvobject.is_null() || riid.is_null() {
                return Err(E_POINTER.into());
            }
            unsafe {
                *ppvobject = std::ptr::null_mut();
            }
            if punkouter.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }

            let filter: IBaseFilter = filter::create_filter(CAMGUARD_QUEUE_NAME);
            unsafe { filter.query(&*riid, ppvobject).ok() }
        }

        fn LockServer(&self, flock: BOOL) -> Result<()> {
            if flock.as_bool() {
                SERVER_LOCKS.fetch_add(1, Ordering::Relaxed);
            } else {
                let _ = SERVER_LOCKS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    Some(v.saturating_sub(1))
                });
            }
            Ok(())
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllMain(
        hinst: HMODULE,
        reason: u32,
        _reserved: *mut c_void,
    ) -> BOOL {
        if reason == DLL_PROCESS_ATTACH {
            DLL_HINSTANCE.store(hinst.0 as isize, Ordering::Relaxed);
            let _ = unsafe { DisableThreadLibraryCalls(hinst) };
        }
        TRUE
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if rclsid.is_null() || riid.is_null() || ppv.is_null() {
            return E_POINTER;
        }
        unsafe {
            *ppv = std::ptr::null_mut();
            if *rclsid != CLSID_CAMGUARD_VCAM {
                return CLASS_E_CLASSNOTAVAILABLE;
            }
            let factory: IClassFactory = CamGuardClassFactory::new().into();
            factory.query(&*riid, ppv)
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllCanUnloadNow() -> HRESULT {
        if ACTIVE_OBJECTS.load(Ordering::Acquire) == 0
            && SERVER_LOCKS.load(Ordering::Acquire) == 0
        {
            S_OK
        } else {
            S_FALSE
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
        match register::register_server() {
            Ok(()) => S_OK,
            Err(err) => err.code(),
        }
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
        match register::unregister_server() {
            Ok(()) => S_OK,
            Err(err) => err.code(),
        }
    }
}

#[cfg(target_os = "windows")]
pub use win::*;
