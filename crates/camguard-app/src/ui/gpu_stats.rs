/// Low-overhead per-process GPU utilization monitor backed by Windows PDH `\GPU Engine` counters.
#[cfg(target_os = "windows")]
pub struct ProcessGpuMonitor {
    query: windows_sys::Win32::System::Performance::PDH_HQUERY,
    counter: windows_sys::Win32::System::Performance::PDH_HCOUNTER,
    // 8-byte aligned backing buffer reused across samples to avoid per-tick allocations.
    buf: Vec<u64>,
}

#[cfg(target_os = "windows")]
unsafe impl Send for ProcessGpuMonitor {}

#[cfg(target_os = "windows")]
impl ProcessGpuMonitor {
    pub fn new_for_current_process() -> Option<Self> {
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::System::Performance::{
            PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhOpenQueryW,
        };

        let mut query = null_mut();
        if unsafe { PdhOpenQueryW(null(), 0, &mut query) } != 0 || query.is_null() {
            return None;
        }

        let path = format!(
            "\\GPU Engine(pid_{}_*)\\Utilization Percentage",
            std::process::id()
        );
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        let mut counter = null_mut();
        if unsafe { PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) } != 0
            || counter.is_null()
        {
            unsafe {
                PdhCloseQuery(query);
            }
            return None;
        }

        // Prime the rate counter (ignore PDH_NO_DATA when no GPU engine exists yet).
        unsafe {
            let _ = PdhCollectQueryData(query);
        }

        Some(Self {
            query,
            counter,
            buf: Vec::new(),
        })
    }

    /// Sample peak utilization percentage across this process's GPU engines (matches Task Manager).
    pub fn sample_pct(&mut self) -> f32 {
        use std::ptr::null_mut;
        use windows_sys::Win32::System::Performance::{
            PdhCollectQueryData, PdhGetFormattedCounterArrayW, PDH_CSTATUS_NEW_DATA,
            PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_MORE_DATA,
        };

        const PDH_NO_DATA: u32 = 0x8000_07D5;

        let collect_status = unsafe { PdhCollectQueryData(self.query) };
        if collect_status == PDH_NO_DATA || collect_status != 0 {
            return 0.0;
        }

        let mut buf_size = 0u32;
        let mut item_count = 0u32;
        let size_status = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                null_mut(),
            )
        };
        if size_status != PDH_MORE_DATA || buf_size == 0 {
            return 0.0;
        }

        let needed_u64s = (buf_size as usize).div_ceil(std::mem::size_of::<u64>());
        if self.buf.len() < needed_u64s {
            self.buf.resize(needed_u64s, 0);
        }

        let status = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                self.buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W,
            )
        };
        if status != 0 || item_count == 0 {
            return 0.0;
        }

        let items = unsafe {
            std::slice::from_raw_parts(
                self.buf.as_ptr() as *const PDH_FMT_COUNTERVALUE_ITEM_W,
                item_count as usize,
            )
        };

        let mut max_pct = 0.0f64;
        for item in items {
            let cstatus = item.FmtValue.CStatus;
            if cstatus == PDH_CSTATUS_VALID_DATA || cstatus == PDH_CSTATUS_NEW_DATA {
                let val = unsafe { item.FmtValue.Anonymous.doubleValue };
                if val.is_finite() && val > max_pct {
                    max_pct = val;
                }
            }
        }

        (max_pct as f32).clamp(0.0, 100.0)
    }
}

#[cfg(target_os = "windows")]
impl Drop for ProcessGpuMonitor {
    fn drop(&mut self) {
        if !self.query.is_null() {
            unsafe {
                windows_sys::Win32::System::Performance::PdhCloseQuery(self.query);
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub struct ProcessGpuMonitor;

#[cfg(not(target_os = "windows"))]
impl ProcessGpuMonitor {
    pub fn new_for_current_process() -> Option<Self> {
        None
    }

    pub fn sample_pct(&mut self) -> f32 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "windows")]
    #[test]
    fn gpu_monitor_initializes_and_returns_bounded_value() {
        let mut mon = ProcessGpuMonitor::new_for_current_process()
            .expect("PDH GPU Engine query should initialize on Windows");
        let pct = mon.sample_pct();
        assert!(pct.is_finite() && (0.0..=100.0).contains(&pct));
    }
}
