use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;

#[derive(Debug, Clone)]
struct StatusStrings {
    source_label: String,
    camera_connected: bool,
    camera_note: Option<String>,
    sink_label: String,
    sink_connected: bool,
    sink_hint: Option<String>,
    hotkey_ok: bool,
    hotkey_note: Option<String>,
    ml_status: String,
}

impl Default for StatusStrings {
    fn default() -> Self {
        Self {
            source_label: "Initializing...".to_owned(),
            camera_connected: false,
            camera_note: None,
            sink_label: "Preview Only".to_owned(),
            sink_connected: false,
            sink_hint: None,
            hotkey_ok: true,
            hotkey_note: None,
            ml_status: String::new(),
        }
    }
}

/// Snapshot of runtime telemetry read by the UI.
#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub paused: bool,
    pub fps: f32,
    pub frame_time_ms: f32,
    pub width: u32,
    pub height: u32,
    pub cpu_pct: f32,
    pub gpu_pct: Option<f32>,
    pub ram_mb: u32,
    pub frames_total: u64,
    pub frames_dropped: u64,
    pub source_label: String,
    pub camera_connected: bool,
    pub camera_note: Option<String>,
    pub sink_label: String,
    pub sink_connected: bool,
    pub sink_hint: Option<String>,
    pub hotkey_ok: bool,
    pub hotkey_note: Option<String>,
    pub ml_status: String,
}

const GPU_UNAVAILABLE: u32 = u32::MAX;

/// Thread-safe runtime telemetry shared between Thread 1 and the UI thread.
#[derive(Debug)]
pub struct SharedTelemetry {
    paused: AtomicBool,
    fps_x10: AtomicU32,
    frame_time_us: AtomicU32,
    width: AtomicU32,
    height: AtomicU32,
    cpu_pct_x10: AtomicU32,
    gpu_pct_x10: AtomicU32,
    ram_mb: AtomicU32,
    frames_total: AtomicU64,
    frames_dropped: AtomicU64,
    strings: Mutex<StatusStrings>,
}

impl Default for SharedTelemetry {
    fn default() -> Self {
        Self {
            paused: AtomicBool::new(false),
            fps_x10: AtomicU32::new(0),
            frame_time_us: AtomicU32::new(0),
            width: AtomicU32::new(0),
            height: AtomicU32::new(0),
            cpu_pct_x10: AtomicU32::new(0),
            gpu_pct_x10: AtomicU32::new(GPU_UNAVAILABLE),
            ram_mb: AtomicU32::new(0),
            frames_total: AtomicU64::new(0),
            frames_dropped: AtomicU64::new(0),
            strings: Mutex::new(StatusStrings::default()),
        }
    }
}

impl SharedTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub fn set_dimensions(&self, width: u32, height: u32) {
        self.width.store(width, Ordering::Relaxed);
        self.height.store(height, Ordering::Relaxed);
    }

    pub fn set_fps(&self, fps: f32) {
        let scaled = (fps.max(0.0) * 10.0).round() as u32;
        self.fps_x10.store(scaled, Ordering::Relaxed);
    }

    pub fn set_frame_time_us(&self, us: u32) {
        self.frame_time_us.store(us, Ordering::Relaxed);
    }

    pub fn set_resource_usage(&self, cpu_pct: f32, gpu_pct: Option<f32>, ram_mb: u32) {
        self.cpu_pct_x10
            .store((cpu_pct.max(0.0) * 10.0).round() as u32, Ordering::Relaxed);
        let gpu_raw = match gpu_pct {
            Some(g) => (g.clamp(0.0, 100.0) * 10.0).round() as u32,
            None => GPU_UNAVAILABLE,
        };
        self.gpu_pct_x10.store(gpu_raw, Ordering::Relaxed);
        self.ram_mb.store(ram_mb, Ordering::Relaxed);
    }

    pub fn inc_frames_total(&self) {
        self.frames_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_frames_dropped(&self) {
        self.frames_dropped.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_source_status(
        &self,
        label: impl Into<String>,
        connected: bool,
        note: Option<String>,
    ) {
        let mut s = self.strings.lock();
        s.source_label = label.into();
        s.camera_connected = connected;
        s.camera_note = note;
    }

    pub fn set_sink_status(&self, label: impl Into<String>, connected: bool, hint: Option<String>) {
        let mut s = self.strings.lock();
        s.sink_label = label.into();
        s.sink_connected = connected;
        s.sink_hint = hint;
    }

    pub fn set_hotkey_status(&self, ok: bool, note: Option<String>) {
        let mut s = self.strings.lock();
        s.hotkey_ok = ok;
        s.hotkey_note = note;
    }

    pub fn set_ml_status(&self, status: impl Into<String>) {
        self.strings.lock().ml_status = status.into();
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let s = self.strings.lock().clone();
        TelemetrySnapshot {
            paused: self.paused.load(Ordering::Relaxed),
            fps: self.fps_x10.load(Ordering::Relaxed) as f32 / 10.0,
            frame_time_ms: self.frame_time_us.load(Ordering::Relaxed) as f32 / 1000.0,
            width: self.width.load(Ordering::Relaxed),
            height: self.height.load(Ordering::Relaxed),
            cpu_pct: self.cpu_pct_x10.load(Ordering::Relaxed) as f32 / 10.0,
            gpu_pct: match self.gpu_pct_x10.load(Ordering::Relaxed) {
                GPU_UNAVAILABLE => None,
                v => Some(v as f32 / 10.0),
            },
            ram_mb: self.ram_mb.load(Ordering::Relaxed),
            frames_total: self.frames_total.load(Ordering::Relaxed),
            frames_dropped: self.frames_dropped.load(Ordering::Relaxed),
            source_label: s.source_label,
            camera_connected: s.camera_connected,
            camera_note: s.camera_note,
            sink_label: s.sink_label,
            sink_connected: s.sink_connected,
            sink_hint: s.sink_hint,
            hotkey_ok: s.hotkey_ok,
            hotkey_note: s.hotkey_note,
            ml_status: s.ml_status,
        }
    }
}
