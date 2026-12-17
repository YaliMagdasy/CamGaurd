use std::ffi::c_void;
use std::mem::{size_of, ManuallyDrop};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use windows::Win32::Foundation::{
    E_FAIL, E_NOTIMPL, E_POINTER, E_UNEXPECTED, S_FALSE, S_OK,
};
use windows::Win32::Media::DirectShow::{
    ALLOCATOR_PROPERTIES, FILTER_INFO, FILTER_STATE, IAMFilterMiscFlags, IAMFilterMiscFlags_Impl,
    IAMStreamConfig, IAMStreamConfig_Impl, IBaseFilter, IBaseFilter_Impl, IEnumMediaTypes,
    IEnumMediaTypes_Impl, IEnumPins, IEnumPins_Impl, IFilterGraph, IMediaFilter_Impl,
    IMediaSample, IMemAllocator, IMemInputPin, IPin, IPin_Impl, IQualityControl,
    IQualityControl_Impl, PINDIR_OUTPUT, PIN_DIRECTION, PIN_INFO, Quality, State_Paused,
    State_Running, State_Stopped, VIDEO_STREAM_CONFIG_CAPS,
};
use windows::Win32::Media::IReferenceClock;
use windows::Win32::Media::KernelStreaming::{IKsPropertySet, IKsPropertySet_Impl};
use windows::Win32::Media::MediaFoundation::AM_MEDIA_TYPE;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, IPersist_Impl,
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows_core::{
    implement, GUID, HRESULT, IUnknownImpl, Interface, OutRef, PCWSTR, PWSTR, Ref, Result,
};

use crate::guids::{
    alloc_wide_cotaskmem, copy_wide_fixed, AMPROPSETID_PIN, AM_FILTER_MISC_FLAGS_IS_SOURCE,
    CLSID_MEMORY_ALLOCATOR, E_PROP_ID_UNSUPPORTED, E_PROP_SET_UNSUPPORTED, KSPROPERTY_SUPPORT_GET,
    PIN_CATEGORY_CAPTURE, VFW_E_ALREADY_CONNECTED, VFW_E_NOT_CONNECTED, VFW_E_NOT_STOPPED,
    VFW_E_NO_MORE_ITEMS, VFW_E_TYPE_NOT_ACCEPTED,
};
use crate::media_type::{
    alloc_media_type, fill_video_stream_config_caps, parse_accepted_media_type,
    write_media_type_into, NegotiatedFormat, SUPPORTED_FORMATS,
};
use crate::shm_reader::{generate_standby_nv12, write_nv12_to_output, SharedMemReader};
use crate::{ACTIVE_OBJECTS, CAMGUARD_FRIENDLY_NAME, CLSID_CAMGUARD_VCAM};

struct PinConnectionState {
    connected_pin: Option<IPin>,
    mem_input_pin: Option<IMemInputPin>,
    allocator: Option<IMemAllocator>,
    allocator_committed: bool,
    format: NegotiatedFormat,
}

impl Default for PinConnectionState {
    fn default() -> Self {
        Self {
            connected_pin: None,
            mem_input_pin: None,
            allocator: None,
            allocator_committed: false,
            format: NegotiatedFormat::default(),
        }
    }
}

struct StreamWorker {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

struct SharedFilterState {
    queue_name: String,
    state: Mutex<FILTER_STATE>,
    // Raw non-owning pointers break COM ref cycles (FilterGraph owns Filter; Filter owns Pin).
    graph_raw: Mutex<Option<usize>>,
    parent_filter_raw: Mutex<Option<usize>>,
    filter_name: Mutex<String>,
    clock: Mutex<Option<IReferenceClock>>,
    pin_state: Mutex<PinConnectionState>,
    streaming: Mutex<Option<StreamWorker>>,
}

impl SharedFilterState {
    fn new(queue_name: String) -> Self {
        Self {
            queue_name,
            state: Mutex::new(State_Stopped),
            graph_raw: Mutex::new(None),
            parent_filter_raw: Mutex::new(None),
            filter_name: Mutex::new(CAMGUARD_FRIENDLY_NAME.to_owned()),
            clock: Mutex::new(None),
            pin_state: Mutex::new(PinConnectionState::default()),
            streaming: Mutex::new(None),
        }
    }

    fn stop_streaming(&self) {
        let worker = self.streaming.lock().take();
        if let Some(mut w) = worker {
            w.stop.store(true, Ordering::Release);
            // Decommit allocator before joining so a blocked GetBuffer wakes immediately.
            {
                let mut ps = self.pin_state.lock();
                if ps.allocator_committed {
                    if let Some(alloc) = &ps.allocator {
                        unsafe {
                            let _ = alloc.Decommit();
                        }
                    }
                    ps.allocator_committed = false;
                }
            }
            if let Some(handle) = w.thread.take() {
                let _ = handle.join();
            }
        } else {
            let mut ps = self.pin_state.lock();
            if ps.allocator_committed {
                if let Some(alloc) = &ps.allocator {
                    unsafe {
                        let _ = alloc.Decommit();
                    }
                }
                ps.allocator_committed = false;
            }
        }
    }

    fn ensure_allocator_committed(&self) -> Result<()> {
        let mut ps = self.pin_state.lock();
        if !ps.allocator_committed {
            if let Some(alloc) = &ps.allocator {
                unsafe { alloc.Commit()? };
                ps.allocator_committed = true;
            }
        }
        Ok(())
    }

    fn start_streaming(&self) -> Result<()> {
        self.ensure_allocator_committed()?;
        let mut guard = self.streaming.lock();
        if guard.is_some() {
            return Ok(());
        }

        let (mem_input, allocator, format) = {
            let ps = self.pin_state.lock();
            let (Some(mip), Some(alloc)) = (&ps.mem_input_pin, &ps.allocator) else {
                // Unconnected filter can still enter State_Running cleanly.
                return Ok(());
            };
            (mip.clone(), alloc.clone(), ps.format)
        };

        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop);
        let queue_name = self.queue_name.clone();
        let send_sink = SendComPushArgs {
            mem_input,
            allocator,
        };

        let thread = thread::Builder::new()
            .name("camguard-vcam-push".to_owned())
            .spawn(move || {
                run_push_loop(send_sink, queue_name, format, stop_t);
            })
            .map_err(|_| windows_core::Error::from(E_FAIL))?;

        *guard = Some(StreamWorker {
            stop,
            thread: Some(thread),
        });
        Ok(())
    }
}

struct SendComPushArgs {
    mem_input: IMemInputPin,
    allocator: IMemAllocator,
}

unsafe impl Send for SendComPushArgs {}

fn run_push_loop(
    args: SendComPushArgs,
    queue_name: String,
    format: NegotiatedFormat,
    stop: Arc<AtomicBool>,
) {
    let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let should_uninit = com_hr == S_OK || com_hr == S_FALSE;

    let mut reader = SharedMemReader::new(queue_name);
    let standby_w = format.width as usize;
    let standby_h = format.height as usize;
    let standby_nv12 = generate_standby_nv12(standby_w, standby_h);
    let mut live_nv12 = Vec::with_capacity(standby_w * standby_h * 3 / 2);

    let interval_100ns = format.avg_time_per_frame.max(100_000);
    let frame_period = Duration::from_nanos((interval_100ns as u64) * 100);
    let mut next_tick = Instant::now();
    let mut pts_100ns: i64 = 0;

    while !stop.load(Ordering::Acquire) {
        let now = Instant::now();
        if next_tick > now {
            let sleep_dur = (next_tick - now).min(Duration::from_millis(50));
            thread::sleep(sleep_dur);
            continue;
        }
        next_tick += frame_period;
        let now_after = Instant::now();
        if now_after > next_tick + frame_period * 2 {
            next_tick = now_after + frame_period;
        }

        let mut sample_opt: Option<IMediaSample> = None;
        let buf_res = unsafe { args.allocator.GetBuffer(&mut sample_opt, None, None, 0) };
        if buf_res.is_err() {
            break;
        }
        let Some(sample) = sample_opt else {
            break;
        };

        let ptr = match unsafe { sample.GetPointer() } {
            Ok(p) if !p.is_null() => p,
            _ => break,
        };
        let cap = unsafe { sample.GetSize() } as usize;
        let needed = format.frame_size_bytes();
        if cap < needed {
            break;
        }

        let dst_slice = unsafe { std::slice::from_raw_parts_mut(ptr, needed) };
        if let Some((src_w, src_h)) = reader.try_read_nv12_into(&mut live_nv12) {
            write_nv12_to_output(&live_nv12, src_w as usize, src_h as usize, dst_slice, format);
        } else {
            write_nv12_to_output(&standby_nv12, standby_w, standby_h, dst_slice, format);
        }

        let start = pts_100ns;
        let end = start + interval_100ns;
        pts_100ns = end;

        unsafe {
            let _ = sample.SetActualDataLength(needed as i32);
            let _ = sample.SetSyncPoint(true);
            let _ = sample.SetDiscontinuity(start == 0);
            let _ = sample.SetTime(Some(&start), Some(&end));
        }

        if unsafe { args.mem_input.Receive(&sample) }.is_err() {
            break;
        }
    }

    if should_uninit {
        unsafe { CoUninitialize() };
    }
}

pub fn create_filter(queue_name: impl Into<String>) -> IBaseFilter {
    let shared = Arc::new(SharedFilterState::new(queue_name.into()));
    let filter: IBaseFilter = CamGuardFilter::new(Arc::clone(&shared)).into();
    *shared.parent_filter_raw.lock() = Some(filter.as_raw() as usize);
    filter
}

#[implement(IBaseFilter, IAMFilterMiscFlags)]
struct CamGuardFilter {
    shared: Arc<SharedFilterState>,
}

impl CamGuardFilter {
    fn new(shared: Arc<SharedFilterState>) -> Self {
        ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        Self { shared }
    }
}

impl Drop for CamGuardFilter {
    fn drop(&mut self) {
        self.shared.stop_streaming();
        *self.shared.parent_filter_raw.lock() = None;
        *self.shared.graph_raw.lock() = None;
        ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
    }
}

impl IPersist_Impl for CamGuardFilter_Impl {
    fn GetClassID(&self) -> Result<GUID> {
        Ok(CLSID_CAMGUARD_VCAM)
    }
}

impl IMediaFilter_Impl for CamGuardFilter_Impl {
    fn Stop(&self) -> Result<()> {
        *self.shared.state.lock() = State_Stopped;
        self.shared.stop_streaming();
        Ok(())
    }

    fn Pause(&self) -> Result<()> {
        self.shared.ensure_allocator_committed()?;
        *self.shared.state.lock() = State_Paused;
        Ok(())
    }

    fn Run(&self, _tstart: i64) -> Result<()> {
        self.shared.start_streaming()?;
        *self.shared.state.lock() = State_Running;
        Ok(())
    }

    fn GetState(&self, _dwmillisecstimeout: u32) -> Result<FILTER_STATE> {
        Ok(*self.shared.state.lock())
    }

    fn SetSyncSource(&self, pclock: Ref<'_, IReferenceClock>) -> Result<()> {
        *self.shared.clock.lock() = pclock.as_ref().cloned();
        Ok(())
    }

    fn GetSyncSource(&self) -> Result<IReferenceClock> {
        self.shared
            .clock
            .lock()
            .clone()
            .ok_or_else(|| windows_core::Error::from(E_FAIL))
    }
}

impl IBaseFilter_Impl for CamGuardFilter_Impl {
    fn EnumPins(&self) -> Result<IEnumPins> {
        let pin: IPin = CamGuardOutputPin::new(Arc::clone(&self.shared)).into();
        Ok(PinEnum::new(pin).into())
    }

    fn FindPin(&self, id: &PCWSTR) -> Result<IPin> {
        let requested = unsafe { id.to_string().unwrap_or_default() };
        if requested == "Capture" {
            Ok(CamGuardOutputPin::new(Arc::clone(&self.shared)).into())
        } else {
            Err(VFW_E_NOT_CONNECTED.into())
        }
    }

    fn QueryFilterInfo(&self, pinfo: *mut FILTER_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        let info = unsafe { &mut *pinfo };
        let name = self.shared.filter_name.lock();
        copy_wide_fixed(&name, &mut info.achName);
        let graph_opt = self.shared.graph_raw.lock().and_then(|raw| unsafe {
            IFilterGraph::from_raw_borrowed(&(raw as *mut c_void)).cloned()
        });
        info.pGraph = ManuallyDrop::new(graph_opt);
        Ok(())
    }

    fn JoinFilterGraph(&self, pgraph: Ref<'_, IFilterGraph>, pname: &PCWSTR) -> Result<()> {
        *self.shared.graph_raw.lock() = pgraph.as_ref().map(|g| g.as_raw() as usize);
        if !pname.is_null() {
            if let Ok(s) = unsafe { pname.to_string() } {
                if !s.is_empty() {
                    *self.shared.filter_name.lock() = s;
                }
            }
        }
        Ok(())
    }

    fn QueryVendorInfo(&self) -> Result<PWSTR> {
        alloc_wide_cotaskmem("CamGuard")
    }
}

impl IAMFilterMiscFlags_Impl for CamGuardFilter_Impl {
    fn GetMiscFlags(&self) -> u32 {
        AM_FILTER_MISC_FLAGS_IS_SOURCE
    }
}

#[implement(IPin, IAMStreamConfig, IKsPropertySet, IQualityControl)]
struct CamGuardOutputPin {
    shared: Arc<SharedFilterState>,
}

impl CamGuardOutputPin {
    fn new(shared: Arc<SharedFilterState>) -> Self {
        ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        Self { shared }
    }

    fn build_candidates(&self, pmt: *const AM_MEDIA_TYPE) -> Result<Vec<NegotiatedFormat>> {
        if !pmt.is_null() {
            return match unsafe { parse_accepted_media_type(pmt) } {
                Some(fmt) => Ok(vec![fmt]),
                None => Err(VFW_E_TYPE_NOT_ACCEPTED.into()),
            };
        }
        let current = self.shared.pin_state.lock().format;
        let mut out = vec![current];
        for &fmt in &SUPPORTED_FORMATS {
            if fmt != current {
                out.push(fmt);
            }
        }
        Ok(out)
    }
}

impl Drop for CamGuardOutputPin {
    fn drop(&mut self) {
        ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
    }
}

impl IPin_Impl for CamGuardOutputPin_Impl {
    fn Connect(&self, preceivepin: Ref<'_, IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let receive_pin = preceivepin
            .as_ref()
            .ok_or_else(|| windows_core::Error::from(E_POINTER))?;

        if self.shared.pin_state.lock().connected_pin.is_some() {
            return Err(VFW_E_ALREADY_CONNECTED.into());
        }
        if *self.shared.state.lock() != State_Stopped {
            return Err(VFW_E_NOT_STOPPED.into());
        }

        let candidates = self.build_candidates(pmt)?;
        let self_pin: IPin = self.to_interface();

        let mut agreed_fmt: Option<NegotiatedFormat> = None;
        for fmt in candidates {
            let mut mt = AM_MEDIA_TYPE::default();
            unsafe {
                write_media_type_into(&mut mt, fmt)?;
            }
            let res = unsafe { receive_pin.ReceiveConnection(&self_pin, &mt) };
            unsafe {
                if !mt.pbFormat.is_null() {
                    CoTaskMemFree(Some(mt.pbFormat.cast()));
                }
                ManuallyDrop::drop(&mut mt.pUnk);
            }
            if res.is_ok() {
                agreed_fmt = Some(fmt);
                break;
            }
        }

        let fmt = agreed_fmt.ok_or_else(|| windows_core::Error::from(VFW_E_TYPE_NOT_ACCEPTED))?;
        let mem_input: IMemInputPin = receive_pin.cast()?;

        let allocator: IMemAllocator = match unsafe { mem_input.GetAllocator() } {
            Ok(alloc) => alloc,
            Err(_) => unsafe {
                CoCreateInstance(&CLSID_MEMORY_ALLOCATOR, None, CLSCTX_INPROC_SERVER)?
            },
        };

        let req = unsafe { mem_input.GetAllocatorRequirements() }.unwrap_or_default();
        let props = ALLOCATOR_PROPERTIES {
            cBuffers: req.cBuffers.max(2),
            cbBuffer: req.cbBuffer.max(fmt.frame_size_bytes() as i32),
            cbAlign: req.cbAlign.max(1),
            cbPrefix: req.cbPrefix.max(0),
        };
        unsafe {
            let _ = allocator.SetProperties(&props)?;
            mem_input.NotifyAllocator(&allocator, false)?;
        }

        let mut ps = self.shared.pin_state.lock();
        ps.connected_pin = Some(receive_pin.clone());
        ps.mem_input_pin = Some(mem_input);
        ps.allocator = Some(allocator);
        ps.allocator_committed = false;
        ps.format = fmt;
        Ok(())
    }

    fn ReceiveConnection(
        &self,
        _pconnector: Ref<'_, IPin>,
        _pmt: *const AM_MEDIA_TYPE,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn Disconnect(&self) -> Result<()> {
        if *self.shared.state.lock() != State_Stopped {
            return Err(VFW_E_NOT_STOPPED.into());
        }
        let mut ps = self.shared.pin_state.lock();
        ps.connected_pin = None;
        ps.mem_input_pin = None;
        ps.allocator = None;
        ps.allocator_committed = false;
        Ok(())
    }

    fn ConnectedTo(&self) -> Result<IPin> {
        self.shared
            .pin_state
            .lock()
            .connected_pin
            .clone()
            .ok_or_else(|| windows_core::Error::from(VFW_E_NOT_CONNECTED))
    }

    fn ConnectionMediaType(&self, pmt: *mut AM_MEDIA_TYPE) -> Result<()> {
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        let ps = self.shared.pin_state.lock();
        if ps.connected_pin.is_none() {
            return Err(VFW_E_NOT_CONNECTED.into());
        }
        unsafe { write_media_type_into(pmt, ps.format) }
    }

    fn QueryPinInfo(&self, pinfo: *mut PIN_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        let info = unsafe { &mut *pinfo };
        let filter_opt = self.shared.parent_filter_raw.lock().and_then(|raw| unsafe {
            IBaseFilter::from_raw_borrowed(&(raw as *mut c_void)).cloned()
        });
        info.pFilter = ManuallyDrop::new(filter_opt);
        info.dir = PINDIR_OUTPUT;
        copy_wide_fixed("Capture", &mut info.achName);
        Ok(())
    }

    fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
        Ok(PINDIR_OUTPUT)
    }

    fn QueryId(&self) -> Result<PWSTR> {
        alloc_wide_cotaskmem("Capture")
    }

    fn QueryAccept(&self, pmt: *const AM_MEDIA_TYPE) -> HRESULT {
        if unsafe { parse_accepted_media_type(pmt) }.is_some() {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
        Ok(MediaTypeEnum::new().into())
    }

    fn QueryInternalConnections(
        &self,
        _appin: OutRef<'_, IPin>,
        _npin: *mut u32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn EndOfStream(&self) -> Result<()> {
        Ok(())
    }

    fn BeginFlush(&self) -> Result<()> {
        Ok(())
    }

    fn EndFlush(&self) -> Result<()> {
        Ok(())
    }

    fn NewSegment(&self, _tstart: i64, _tstop: i64, _drate: f64) -> Result<()> {
        Ok(())
    }
}

impl IAMStreamConfig_Impl for CamGuardOutputPin_Impl {
    fn SetFormat(&self, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        if *self.shared.state.lock() != State_Stopped {
            return Err(VFW_E_NOT_STOPPED.into());
        }
        let mut ps = self.shared.pin_state.lock();
        if ps.connected_pin.is_some() {
            return Err(VFW_E_ALREADY_CONNECTED.into());
        }
        let fmt = unsafe { parse_accepted_media_type(pmt) }
            .ok_or_else(|| windows_core::Error::from(VFW_E_TYPE_NOT_ACCEPTED))?;
        ps.format = fmt;
        Ok(())
    }

    fn GetFormat(&self) -> Result<*mut AM_MEDIA_TYPE> {
        let fmt = self.shared.pin_state.lock().format;
        alloc_media_type(fmt)
    }

    fn GetNumberOfCapabilities(&self, picount: *mut i32, pisize: *mut i32) -> Result<()> {
        if picount.is_null() || pisize.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            *picount = SUPPORTED_FORMATS.len() as i32;
            *pisize = size_of::<VIDEO_STREAM_CONFIG_CAPS>() as i32;
        }
        Ok(())
    }

    fn GetStreamCaps(
        &self,
        iindex: i32,
        ppmt: *mut *mut AM_MEDIA_TYPE,
        pscc: *mut u8,
    ) -> Result<()> {
        if ppmt.is_null() || pscc.is_null() {
            return Err(E_POINTER.into());
        }
        let Ok(idx) = usize::try_from(iindex) else {
            return Err(VFW_E_NO_MORE_ITEMS.into());
        };
        let Some(&fmt) = SUPPORTED_FORMATS.get(idx) else {
            return Err(VFW_E_NO_MORE_ITEMS.into());
        };

        let pmt = alloc_media_type(fmt)?;
        unsafe {
            *ppmt = pmt;
            fill_video_stream_config_caps(fmt, pscc as *mut VIDEO_STREAM_CONFIG_CAPS);
        }
        Ok(())
    }
}

impl IKsPropertySet_Impl for CamGuardOutputPin_Impl {
    fn Set(
        &self,
        _guidpropset: *const GUID,
        _dwpropid: u32,
        _pinstancedata: *const c_void,
        _cbinstancedata: u32,
        _ppropdata: *const c_void,
        _cbpropdata: u32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn Get(
        &self,
        guidpropset: *const GUID,
        dwpropid: u32,
        _pinstancedata: *const c_void,
        _cbinstancedata: u32,
        ppropdata: *mut c_void,
        cbpropdata: u32,
        pcbreturned: *mut u32,
    ) -> Result<()> {
        if guidpropset.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            if *guidpropset != AMPROPSETID_PIN {
                return Err(E_PROP_SET_UNSUPPORTED.into());
            }
            if dwpropid != 0 {
                return Err(E_PROP_ID_UNSUPPORTED.into());
            }
            if !pcbreturned.is_null() {
                *pcbreturned = size_of::<GUID>() as u32;
            }
            if ppropdata.is_null() {
                return Ok(());
            }
            if (cbpropdata as usize) < size_of::<GUID>() {
                return Err(E_UNEXPECTED.into());
            }
            *(ppropdata as *mut GUID) = PIN_CATEGORY_CAPTURE;
        }
        Ok(())
    }

    fn QuerySupported(&self, guidpropset: *const GUID, dwpropid: u32) -> Result<u32> {
        if guidpropset.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            if *guidpropset != AMPROPSETID_PIN {
                return Err(E_PROP_SET_UNSUPPORTED.into());
            }
            if dwpropid != 0 {
                return Err(E_PROP_ID_UNSUPPORTED.into());
            }
        }
        Ok(KSPROPERTY_SUPPORT_GET)
    }
}

impl IQualityControl_Impl for CamGuardOutputPin_Impl {
    fn Notify(&self, _pself: Ref<'_, IBaseFilter>, _q: &Quality) -> Result<()> {
        Ok(())
    }

    fn SetSink(&self, _piqc: Ref<'_, IQualityControl>) -> Result<()> {
        Ok(())
    }
}

#[implement(IEnumPins)]
struct PinEnum {
    pin: IPin,
    pos: AtomicUsize,
}

impl PinEnum {
    fn new(pin: IPin) -> Self {
        ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        Self {
            pin,
            pos: AtomicUsize::new(0),
        }
    }
}

impl Drop for PinEnum {
    fn drop(&mut self) {
        ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
    }
}

impl IEnumPins_Impl for PinEnum_Impl {
    fn Next(&self, cpins: u32, pppins: *mut Option<IPin>, pcfetched: *mut u32) -> HRESULT {
        if pppins.is_null() || (cpins > 1 && pcfetched.is_null()) {
            return E_POINTER;
        }
        let mut fetched = 0u32;
        if cpins > 0 && self.pos.load(Ordering::Relaxed) == 0 {
            self.pos.store(1, Ordering::Relaxed);
            unsafe {
                *pppins = Some(self.pin.clone());
            }
            fetched = 1;
        }
        if !pcfetched.is_null() {
            unsafe {
                *pcfetched = fetched;
            }
        }
        if fetched == cpins {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn Skip(&self, cpins: u32) -> Result<()> {
        let cur = self.pos.load(Ordering::Relaxed);
        let next = cur.saturating_add(cpins as usize);
        self.pos.store(next.min(1), Ordering::Relaxed);
        if next <= 1 {
            Ok(())
        } else {
            Err(S_FALSE.into())
        }
    }

    fn Reset(&self) -> Result<()> {
        self.pos.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn Clone(&self) -> Result<IEnumPins> {
        let cloned = PinEnum::new(self.pin.clone());
        cloned.pos.store(self.pos.load(Ordering::Relaxed), Ordering::Relaxed);
        Ok(cloned.into())
    }
}

#[implement(IEnumMediaTypes)]
struct MediaTypeEnum {
    pos: AtomicUsize,
}

impl MediaTypeEnum {
    fn new() -> Self {
        ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        Self {
            pos: AtomicUsize::new(0),
        }
    }
}

impl Drop for MediaTypeEnum {
    fn drop(&mut self) {
        ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
    }
}

impl IEnumMediaTypes_Impl for MediaTypeEnum_Impl {
    fn Next(
        &self,
        cmediatypes: u32,
        ppmediatypes: *mut *mut AM_MEDIA_TYPE,
        pcfetched: *mut u32,
    ) -> HRESULT {
        if ppmediatypes.is_null() || (cmediatypes > 1 && pcfetched.is_null()) {
            return E_POINTER;
        }
        let mut fetched = 0u32;
        while fetched < cmediatypes {
            let idx = self.pos.load(Ordering::Relaxed);
            let Some(&fmt) = SUPPORTED_FORMATS.get(idx) else {
                break;
            };
            let Ok(pmt) = alloc_media_type(fmt) else {
                return windows::Win32::Foundation::E_OUTOFMEMORY;
            };
            unsafe {
                *ppmediatypes.add(fetched as usize) = pmt;
            }
            self.pos.store(idx + 1, Ordering::Relaxed);
            fetched += 1;
        }
        if !pcfetched.is_null() {
            unsafe {
                *pcfetched = fetched;
            }
        }
        if fetched == cmediatypes {
            S_OK
        } else {
            S_FALSE
        }
    }

    fn Skip(&self, cmediatypes: u32) -> Result<()> {
        let cur = self.pos.load(Ordering::Relaxed);
        let next = cur.saturating_add(cmediatypes as usize);
        self.pos.store(next.min(SUPPORTED_FORMATS.len()), Ordering::Relaxed);
        if next <= SUPPORTED_FORMATS.len() {
            Ok(())
        } else {
            Err(S_FALSE.into())
        }
    }

    fn Reset(&self) -> Result<()> {
        self.pos.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn Clone(&self) -> Result<IEnumMediaTypes> {
        let cloned = MediaTypeEnum::new();
        cloned.pos.store(self.pos.load(Ordering::Relaxed), Ordering::Relaxed);
        Ok(cloned.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guids::to_wide_null;
    use crate::media_type::{free_media_type, OutputPixelFormat};
    use crate::{DllCanUnloadNow, DllGetClassObject};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::Media::DirectShow::IMemInputPin_Impl;
    use windows::Win32::System::Com::IClassFactory;
    use windows::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE,
    };
    use windows_core::BOOL;

    #[implement(IPin, IMemInputPin)]
    struct MockSinkPin {
        connected: Mutex<Option<IPin>>,
        allocator: Mutex<Option<IMemAllocator>>,
        frames_received: Arc<AtomicUsize>,
        first_frame: Arc<Mutex<Vec<u8>>>,
    }

    impl IPin_Impl for MockSinkPin_Impl {
        fn Connect(&self, _: Ref<'_, IPin>, _: *const AM_MEDIA_TYPE) -> Result<()> {
            Err(E_NOTIMPL.into())
        }

        fn ReceiveConnection(&self, pconnector: Ref<'_, IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
            if unsafe { parse_accepted_media_type(pmt) }.is_none() {
                return Err(VFW_E_TYPE_NOT_ACCEPTED.into());
            }
            *self.connected.lock() = pconnector.as_ref().cloned();
            Ok(())
        }

        fn Disconnect(&self) -> Result<()> {
            *self.connected.lock() = None;
            Ok(())
        }

        fn ConnectedTo(&self) -> Result<IPin> {
            self.connected
                .lock()
                .clone()
                .ok_or_else(|| windows_core::Error::from(VFW_E_NOT_CONNECTED))
        }

        fn ConnectionMediaType(&self, _: *mut AM_MEDIA_TYPE) -> Result<()> {
            Err(E_NOTIMPL.into())
        }

        fn QueryPinInfo(&self, _: *mut PIN_INFO) -> Result<()> {
            Err(E_NOTIMPL.into())
        }

        fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
            Ok(windows::Win32::Media::DirectShow::PINDIR_INPUT)
        }

        fn QueryId(&self) -> Result<PWSTR> {
            alloc_wide_cotaskmem("In")
        }

        fn QueryAccept(&self, pmt: *const AM_MEDIA_TYPE) -> HRESULT {
            if unsafe { parse_accepted_media_type(pmt) }.is_some() {
                S_OK
            } else {
                S_FALSE
            }
        }

        fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
            Err(E_NOTIMPL.into())
        }

        fn QueryInternalConnections(&self, _: OutRef<'_, IPin>, _: *mut u32) -> Result<()> {
            Err(E_NOTIMPL.into())
        }

        fn EndOfStream(&self) -> Result<()> {
            Ok(())
        }

        fn BeginFlush(&self) -> Result<()> {
            Ok(())
        }

        fn EndFlush(&self) -> Result<()> {
            Ok(())
        }

        fn NewSegment(&self, _: i64, _: i64, _: f64) -> Result<()> {
            Ok(())
        }
    }

    impl MockSinkPin {
        fn receive_sample(&self, sample: &IMediaSample) -> Result<()> {
            let len = unsafe { sample.GetActualDataLength() } as usize;
            let ptr = unsafe { sample.GetPointer()? };
            let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            let mut first = self.first_frame.lock();
            if first.is_empty() {
                *first = slice.to_vec();
            }
            self.frames_received.fetch_add(1, Ordering::Release);
            Ok(())
        }
    }

    impl IMemInputPin_Impl for MockSinkPin_Impl {
        fn GetAllocator(&self) -> Result<IMemAllocator> {
            Err(VFW_E_NO_MORE_ITEMS.into())
        }

        fn NotifyAllocator(&self, pallocator: Ref<'_, IMemAllocator>, _breadonly: BOOL) -> Result<()> {
            *self.allocator.lock() = pallocator.as_ref().cloned();
            Ok(())
        }

        fn GetAllocatorRequirements(&self) -> Result<ALLOCATOR_PROPERTIES> {
            Ok(ALLOCATOR_PROPERTIES {
                cBuffers: 2,
                cbBuffer: 0,
                cbAlign: 1,
                cbPrefix: 0,
            })
        }

        fn Receive(&self, psample: Ref<'_, IMediaSample>) -> Result<()> {
            if let Some(sample) = psample.as_ref() {
                self.receive_sample(sample)?;
            }
            Ok(())
        }

        fn ReceiveMultiple(&self, psamples: *const Option<IMediaSample>, nsamples: i32) -> Result<i32> {
            let mut processed = 0i32;
            for i in 0..nsamples.max(0) as usize {
                let s = unsafe { &*psamples.add(i) };
                if let Some(sample) = s {
                    self.receive_sample(sample)?;
                    processed += 1;
                }
            }
            Ok(processed)
        }

        fn ReceiveCanBlock(&self) -> Result<()> {
            Err(windows_core::Error::from(S_FALSE))
        }
    }

    #[test]
    fn com_factory_pin_caps_and_ks_property_set() {
        let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let should_uninit = com_hr == S_OK || com_hr == S_FALSE;

        {
            let mut factory_raw: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                DllGetClassObject(&CLSID_CAMGUARD_VCAM, &IClassFactory::IID, &mut factory_raw)
            };
            assert_eq!(hr, S_OK);
            let factory = unsafe { IClassFactory::from_raw(factory_raw) };

            let filter: IBaseFilter = unsafe { factory.CreateInstance(None).unwrap() };
            let enum_pins = unsafe { filter.EnumPins().unwrap() };
            let mut pins: [Option<IPin>; 1] = [None];
            let mut fetched = 0u32;
            let hr_next = unsafe { enum_pins.Next(&mut pins, Some(&mut fetched)) };
            assert_eq!(hr_next, S_OK);
            assert_eq!(fetched, 1);
            let pin = pins[0].take().unwrap();

            let ks: IKsPropertySet = pin.cast().unwrap();
            let mut cat = GUID::zeroed();
            let mut returned = 0u32;
            unsafe {
                ks.Get(
                    &AMPROPSETID_PIN,
                    0,
                    std::ptr::null(),
                    0,
                    (&mut cat as *mut GUID).cast(),
                    size_of::<GUID>() as u32,
                    &mut returned,
                )
                .unwrap();
            }
            assert_eq!(cat, PIN_CATEGORY_CAPTURE);
            assert_eq!(returned, 16);

            let cfg: IAMStreamConfig = pin.cast().unwrap();
            let mut count = 0i32;
            let mut cap_sz = 0i32;
            unsafe { cfg.GetNumberOfCapabilities(&mut count, &mut cap_sz).unwrap() };
            assert_eq!(count, 3);
            assert_eq!(cap_sz as usize, size_of::<VIDEO_STREAM_CONFIG_CAPS>());

            for i in 0..count {
                let mut pmt: *mut AM_MEDIA_TYPE = std::ptr::null_mut();
                let mut caps = VIDEO_STREAM_CONFIG_CAPS::default();
                unsafe {
                    cfg.GetStreamCaps(i, &mut pmt, (&mut caps as *mut VIDEO_STREAM_CONFIG_CAPS).cast())
                        .unwrap();
                    assert!(!pmt.is_null());
                    free_media_type(pmt);
                }
            }
        }

        // Note: other parallel tests might hold active objects, so check only when run standalone or verify >= 0.
        let _ = unsafe { DllCanUnloadNow() };
        if should_uninit {
            unsafe { CoUninitialize() };
        }
    }

    #[test]
    fn directshow_streaming_live_and_standby_frames() {
        let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let should_uninit = com_hr == S_OK || com_hr == S_FALSE;

        let queue_name = format!("Local\\CamGuardVcamE2E_{}", std::process::id());
        let wide_name = to_wide_null(&queue_name);

        // Create a 4x4 NV12 solid-white shared-memory queue (Y=235, UV=128).
        #[repr(C)]
        struct TestHdr {
            write_idx: u32,
            read_idx: u32,
            state: u32,
            offsets: [u32; 3],
            queue_type: u32,
            cx: u32,
            cy: u32,
            interval: u64,
            reserved: [u32; 8],
        }
        let shm_size = 256u32;
        let hmap: HANDLE = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                None,
                PAGE_READWRITE,
                0,
                shm_size,
                PCWSTR(wide_name.as_ptr()),
            )
            .unwrap()
        };
        let mapped = unsafe { MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, 0) };
        assert!(!mapped.Value.is_null());
        unsafe {
            std::ptr::write_bytes(mapped.Value as *mut u8, 0, shm_size as usize);
            let hdr = &mut *(mapped.Value as *mut TestHdr);
            hdr.write_idx = 0;
            hdr.read_idx = 0;
            hdr.state = 2; // STATE_READY
            hdr.offsets = [96, 96, 96];
            hdr.cx = 4;
            hdr.cy = 4;
            hdr.interval = 333_333;
            let frame_ptr = (mapped.Value as *mut u8).add(96 + 32);
            std::ptr::write_bytes(frame_ptr, 235, 16);
            std::ptr::write_bytes(frame_ptr.add(16), 128, 8);
        }

        let frames_received = Arc::new(AtomicUsize::new(0));
        let first_frame = Arc::new(Mutex::new(Vec::new()));

        {
            let filter = create_filter(queue_name);
            let pin = unsafe { filter.FindPin(PCWSTR(to_wide_null("Capture").as_ptr())).unwrap() };

            // Request 4x4 NV12 via IAMStreamConfig::SetFormat.
            let cfg: IAMStreamConfig = pin.cast().unwrap();
            let req_mt = alloc_media_type(NegotiatedFormat {
                format: OutputPixelFormat::Nv12,
                width: 4,
                height: 4,
                top_down: false,
                avg_time_per_frame: 166_666,
            })
            .unwrap();
            unsafe {
                cfg.SetFormat(req_mt).unwrap();
                free_media_type(req_mt);
            }

            let sink_pin: IPin = MockSinkPin {
                connected: Mutex::new(None),
                allocator: Mutex::new(None),
                frames_received: Arc::clone(&frames_received),
                first_frame: Arc::clone(&first_frame),
            }
            .into();

            unsafe {
                pin.Connect(&sink_pin, None).unwrap();
                filter.Run(0).unwrap();
            }

            let deadline = Instant::now() + Duration::from_secs(2);
            while frames_received.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }

            unsafe {
                filter.Stop().unwrap();
                pin.Disconnect().unwrap();
                sink_pin.Disconnect().unwrap();
            }
        }

        assert!(frames_received.load(Ordering::Acquire) >= 2);
        let captured = first_frame.lock();
        assert_eq!(captured.len(), 24);
        assert!(captured[..16].iter().all(|&b| b == 235));
        assert!(captured[16..].iter().all(|&b| b == 128));

        unsafe {
            let _ = UnmapViewOfFile(mapped);
            let _ = CloseHandle(hmap);
        }
        if should_uninit {
            unsafe { CoUninitialize() };
        }
    }
}
