use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, RecvTimeoutError, Sender};
use parking_lot::Mutex;

use camguard_core::config::{
    AppConfig, CameraConfig, ComputeDevice, DefenseConfig, OutputConfig, PerformancePreset,
};
use camguard_core::frame::{FrameMeta, PreallocatedFrame, PreviewSlot, RoiScratchpad};
use camguard_core::pipeline::DefensePipeline;
use camguard_core::roi::DetectionSnapshot;
use camguard_core::telemetry::SharedTelemetry;
use camguard_ml::worker::InferenceWorker;

use crate::capture::{self, CaptureError, VideoSource};
use crate::output::{self, null_sink::NullSink, VirtualCamSink};

/// Commands sent asynchronously from the UI or hotkey handler to Thread 1.
#[derive(Debug, Clone)]
pub enum RuntimeCommand {
    UpdateDefenses(DefenseConfig),
    SetPreset(PerformancePreset),
    SetComputeDevice(ComputeDevice),
    SetCameraSource(String),
    ReconnectSink,
    SetOutputEnabled(bool),
}

/// Handle controlling the real-time 30 FPS Thread 1 capture/filter/sink loop.
pub struct RuntimeHandle {
    cmd_tx: Sender<RuntimeCommand>,
    paused: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    preview: Arc<PreviewSlot>,
    telemetry: Arc<SharedTelemetry>,
    latest_rois: Arc<Mutex<DetectionSnapshot>>,
    thread: Option<JoinHandle<()>>,
}

impl RuntimeHandle {
    pub fn spawn(initial_config: AppConfig, max_frames: Option<u64>) -> Self {
        Self::spawn_with_opener_impl(initial_config, max_frames, true, capture::open_source)
    }

    #[cfg(test)]
    pub(crate) fn spawn_with_opener<F>(
        initial_config: AppConfig,
        max_frames: Option<u64>,
        opener: F,
    ) -> Self
    where
        F: FnMut(&CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError> + Send + 'static,
    {
        Self::spawn_with_opener_impl(initial_config, max_frames, false, opener)
    }

    fn spawn_with_opener_impl<F>(
        initial_config: AppConfig,
        max_frames: Option<u64>,
        enable_ml: bool,
        opener: F,
    ) -> Self
    where
        F: FnMut(&CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError> + Send + 'static,
    {
        let (cmd_tx, cmd_rx) = unbounded();
        let paused = Arc::new(AtomicBool::new(initial_config.paused));
        let stop = Arc::new(AtomicBool::new(false));
        let preview = Arc::new(PreviewSlot::new());
        let telemetry = Arc::new(SharedTelemetry::new());
        let latest_rois = Arc::new(Mutex::new(DetectionSnapshot::default()));
        telemetry.set_paused(initial_config.paused);

        let paused_t = Arc::clone(&paused);
        let stop_t = Arc::clone(&stop);
        let preview_t = Arc::clone(&preview);
        let telemetry_t = Arc::clone(&telemetry);
        let latest_rois_t = Arc::clone(&latest_rois);

        let thread = thread::Builder::new()
            .name("camguard-rt".to_owned())
            .spawn(move || {
                run_realtime_loop(
                    initial_config,
                    max_frames,
                    enable_ml,
                    opener,
                    cmd_rx,
                    paused_t,
                    stop_t,
                    preview_t,
                    telemetry_t,
                    latest_rois_t,
                );
            })
            .expect("failed to spawn camguard-rt thread");

        Self {
            cmd_tx,
            paused,
            stop,
            preview,
            telemetry,
            latest_rois,
            thread: Some(thread),
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn paused_arc(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.paused)
    }

    pub fn toggle_pause(&self) -> bool {
        let prev = self.paused.fetch_xor(true, Ordering::Relaxed);
        let now_paused = !prev;
        self.telemetry.set_paused(now_paused);
        now_paused
    }

    pub fn send(&self, cmd: RuntimeCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn preview(&self) -> &Arc<PreviewSlot> {
        &self.preview
    }

    pub fn telemetry(&self) -> &Arc<SharedTelemetry> {
        &self.telemetry
    }

    pub fn latest_rois(&self) -> DetectionSnapshot {
        self.latest_rois.lock().clone()
    }

    /// Block until the worker thread exits naturally (used by `--headless-frames` and tests).
    pub fn wait(&mut self) {
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }

    /// Signal the worker thread to stop and join it.
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RuntimeHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct LoopState {
    config: AppConfig,
    source: Option<Box<dyn VideoSource>>,
    sink: Box<dyn VirtualCamSink>,
    w: u32,
    h: u32,
    fps: u32,
    sink_active_for_camera: bool,
    consecutive_read_errors: u32,
    frame: PreallocatedFrame,
    scratch: RoiScratchpad,
    window_start: Instant,
    window_frames: u32,
    ema_proc_us: f64,
}

impl LoopState {
    fn open_camera<F>(&mut self, opener: &mut F, telemetry: &SharedTelemetry)
    where
        F: FnMut(&CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError>,
    {
        // Release the previous camera handle before opening a new one.
        self.source = None;
        match opener(&self.config.camera) {
            Ok(new_src) => {
                let (nw, nh) = new_src.resolution();
                let nfps = new_src.fps();
                telemetry.set_source_status(new_src.name(), true, None);
                if !self.sink_active_for_camera || (nw, nh) != (self.w, self.h) || nfps != self.fps
                {
                    self.w = nw;
                    self.h = nh;
                    self.fps = nfps;
                    self.frame.ensure_size(self.w, self.h);
                    self.scratch =
                        RoiScratchpad::new((self.w as usize) * (self.h as usize) * 3 / 4);
                    telemetry.set_dimensions(self.w, self.h);
                    self.sink = Box::new(NullSink);
                    self.sink = open_and_report_sink(
                        &self.config.output,
                        self.w,
                        self.h,
                        self.fps,
                        telemetry,
                    );
                    self.sink_active_for_camera = true;
                }
                self.source = Some(new_src);
                self.consecutive_read_errors = 0;
                self.window_frames = 0;
                self.window_start = Instant::now();
                self.ema_proc_us = 0.0;
            }
            Err(err) => {
                tracing::warn!(error = %err, "Camera source unavailable");
                self.w = 0;
                self.h = 0;
                self.fps = 0;
                self.sink_active_for_camera = false;
                self.sink = Box::new(NullSink);
                self.sink = report_no_camera(&err, &self.config.output, telemetry);
            }
        }
    }

    fn handle_command<F>(
        &mut self,
        cmd: RuntimeCommand,
        opener: &mut F,
        telemetry: &SharedTelemetry,
    ) where
        F: FnMut(&CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError>,
    {
        match cmd {
            RuntimeCommand::UpdateDefenses(defenses) => {
                self.config.defenses = defenses;
            }
            RuntimeCommand::SetPreset(preset) => {
                self.config.preset = preset;
            }
            RuntimeCommand::SetComputeDevice(device) => {
                self.config.compute_device = device;
            }
            RuntimeCommand::SetCameraSource(src_id) => {
                self.config.camera.source = src_id;
                self.open_camera(opener, telemetry);
            }
            RuntimeCommand::ReconnectSink => {
                self.sink = Box::new(NullSink);
                if self.source.is_some() {
                    self.sink = open_and_report_sink(
                        &self.config.output,
                        self.w,
                        self.h,
                        self.fps,
                        telemetry,
                    );
                    self.sink_active_for_camera = true;
                } else {
                    self.sink = report_standby_sink(&self.config.output, telemetry);
                    self.sink_active_for_camera = false;
                }
            }
            RuntimeCommand::SetOutputEnabled(enabled) => {
                self.config.output.enabled = enabled;
                self.sink = Box::new(NullSink);
                if self.source.is_some() {
                    self.sink = open_and_report_sink(
                        &self.config.output,
                        self.w,
                        self.h,
                        self.fps,
                        telemetry,
                    );
                    self.sink_active_for_camera = true;
                } else {
                    self.sink = report_standby_sink(&self.config.output, telemetry);
                    self.sink_active_for_camera = false;
                }
            }
        }
    }
}

fn resolve_model_dir() -> PathBuf {
    let cwd_models = PathBuf::from("models");
    if cwd_models.is_dir() {
        return cwd_models;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("models");
        }
    }
    cwd_models
}

fn any_face_defense_enabled(def: &DefenseConfig) -> bool {
    def.reflection.enabled || def.eye_gaze.enabled || def.lip_reading.enabled
}

#[allow(clippy::too_many_arguments)]
fn run_realtime_loop<F>(
    config: AppConfig,
    max_frames: Option<u64>,
    enable_ml: bool,
    mut opener: F,
    cmd_rx: crossbeam_channel::Receiver<RuntimeCommand>,
    paused: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    preview: Arc<PreviewSlot>,
    telemetry: Arc<SharedTelemetry>,
    latest_rois: Arc<Mutex<DetectionSnapshot>>,
) where
    F: FnMut(&CameraConfig) -> Result<Box<dyn VideoSource>, CaptureError>,
{
    let start_instant = Instant::now();
    let mut state = LoopState {
        config,
        source: None,
        sink: Box::new(NullSink),
        w: 0,
        h: 0,
        fps: 0,
        sink_active_for_camera: false,
        consecutive_read_errors: 0,
        frame: PreallocatedFrame::new(0, 0),
        scratch: RoiScratchpad::new(0),
        window_start: start_instant,
        window_frames: 0,
        ema_proc_us: 0.0,
    };

    let worker = if enable_ml {
        InferenceWorker::spawn(
            resolve_model_dir(),
            state.config.compute_device,
            state.config.preset.inference_size(),
        )
    } else {
        InferenceWorker::new_disabled()
    };

    state.open_camera(&mut opener, &telemetry);

    let mut pipeline = DefensePipeline::new();
    let empty_rois = DetectionSnapshot::default();
    let mut seq: u64 = 0;
    let mut was_ml_active = false;
    let mut last_status_gen = 0u64;
    let mut last_device = state.config.compute_device;
    let mut last_preset = state.config.preset;

    while !stop.load(Ordering::Relaxed) {
        let cur_status_gen = worker.status_generation();
        if cur_status_gen != last_status_gen {
            let cur_ml_status = worker.status();
            telemetry.set_ml_status(&cur_ml_status);
            last_status_gen = cur_status_gen;
        }

        // 1. Drain UI/hotkey commands without blocking.
        while let Ok(cmd) = cmd_rx.try_recv() {
            state.handle_command(cmd, &mut opener, &telemetry);
        }
        if state.config.compute_device != last_device || state.config.preset != last_preset {
            last_device = state.config.compute_device;
            last_preset = state.config.preset;
            worker.reconfigure(last_device, last_preset.inference_size());
        }

        // 2. If no camera is connected, wait for commands without burning CPU.
        if state.source.is_none() {
            if was_ml_active {
                worker.clear_detections();
                latest_rois.lock().rois.clear();
                was_ml_active = false;
            }
            if max_frames.is_some() {
                break;
            }
            match cmd_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(cmd) => state.handle_command(cmd, &mut opener, &telemetry),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }

        // 3. Capture frame into pre-allocated RGB24 buffer.
        let read_res = match state.source.as_mut() {
            Some(src) => src.read_frame_rgb(&mut state.frame),
            None => continue,
        };
        if let Err(err) = read_res {
            tracing::warn!(error = %err, "Frame capture failed");
            telemetry.inc_frames_dropped();
            state.consecutive_read_errors += 1;
            if state.consecutive_read_errors >= 60 {
                state.source = None;
                state.w = 0;
                state.h = 0;
                state.fps = 0;
                state.sink_active_for_camera = false;
                state.sink = Box::new(NullSink);
                state.sink = report_no_camera(&err, &state.config.output, &telemetry);
                worker.clear_detections();
                latest_rois.lock().rois.clear();
                was_ml_active = false;
            } else {
                thread::sleep(Duration::from_millis(10));
            }
            continue;
        }
        state.consecutive_read_errors = 0;

        let (fw, fh) = (state.frame.width(), state.frame.height());
        if (fw, fh) != (state.w, state.h) {
            state.w = fw;
            state.h = fh;
            telemetry.set_dimensions(state.w, state.h);
            state.sink = Box::new(NullSink);
            state.sink = open_and_report_sink(
                &state.config.output,
                state.w,
                state.h,
                state.fps,
                &telemetry,
            );
            state.sink_active_for_camera = true;
        }

        let proc_start = Instant::now();
        seq = seq.wrapping_add(1);
        let timestamp_ns = start_instant.elapsed().as_nanos() as u64;
        let meta = FrameMeta {
            width: state.w,
            height: state.h,
            sequence: seq,
            timestamp_ns,
        };

        // 4. Submit periodic frames to Thread 2 (YuNet) & apply defense pipeline.
        let is_paused = paused.load(Ordering::Relaxed);
        if is_paused || !any_face_defense_enabled(&state.config.defenses) {
            if was_ml_active {
                worker.clear_detections();
                latest_rois.lock().rois.clear();
                was_ml_active = false;
            }
            pipeline.process(
                &mut state.frame,
                &meta,
                &empty_rois,
                &state.config.defenses,
                is_paused,
                &mut state.scratch,
            );
        } else {
            was_ml_active = true;
            let stride = state.config.preset.inference_stride().max(1) as u64;
            if seq == 1 || seq.is_multiple_of(stride) {
                let (iw, ih) = state.config.preset.inference_size();
                worker.try_submit_frame(
                    state.frame.as_slice(),
                    state.w,
                    state.h,
                    iw,
                    ih,
                    state.config.compute_device,
                );
            }
            let rois = worker.latest_detections();
            pipeline.process(
                &mut state.frame,
                &meta,
                &rois,
                &state.config.defenses,
                false,
                &mut state.scratch,
            );
            if let Some(mut guard) = latest_rois.try_lock() {
                *guard = rois;
            }
        }

        // 5. Push to virtual camera sink (never blocks on UI).
        if state.sink.is_connected() {
            if let Err(err) = state.sink.write_frame_rgb(
                state.frame.as_slice(),
                state.w,
                state.h,
                timestamp_ns,
            ) {
                let msg =
                    format!("Virtual camera write error ({err}) - switched to preview-only");
                tracing::warn!("{msg}");
                state.sink = Box::new(NullSink);
                telemetry.set_sink_status(state.sink.name(), false, Some(msg));
            }
        }

        // 6. Publish preview only when UI preview is open & visible.
        preview.try_publish_from_rgb(state.frame.as_slice(), state.w, state.h, seq);

        // 7. Update telemetry counters.
        let proc_us = proc_start.elapsed().as_micros() as f64;
        state.ema_proc_us = if state.ema_proc_us == 0.0 {
            proc_us
        } else {
            state.ema_proc_us * 0.85 + proc_us * 0.15
        };
        telemetry.set_frame_time_us(state.ema_proc_us.round() as u32);
        telemetry.inc_frames_total();

        state.window_frames += 1;
        let win_elapsed = state.window_start.elapsed();
        if win_elapsed >= Duration::from_millis(500) {
            let measured_fps = state.window_frames as f32 / win_elapsed.as_secs_f32();
            telemetry.set_fps(measured_fps);
            state.window_frames = 0;
            state.window_start = Instant::now();
        }

        if let Some(limit) = max_frames {
            if seq >= limit {
                let total_elapsed = start_instant.elapsed().as_secs_f32().max(0.001);
                telemetry.set_fps(seq as f32 / total_elapsed);
                break;
            }
        }
    }
}

fn report_standby_sink(
    output_cfg: &OutputConfig,
    telemetry: &SharedTelemetry,
) -> Box<dyn VirtualCamSink> {
    if !output_cfg.enabled {
        telemetry.set_sink_status(
            "Disabled",
            false,
            Some("Virtual camera output is disabled".to_owned()),
        );
        return Box::new(NullSink);
    }

    #[cfg(target_os = "windows")]
    {
        use crate::output::win_shm::{is_registered, WinVirtualCamKind};
        if !is_registered(WinVirtualCamKind::CamGuard) && !is_registered(WinVirtualCamKind::Obs) {
            telemetry.set_sink_status(
                "No Virtual Camera",
                false,
                Some(
                    "CamGuard Virtual Camera not installed - click 'Install Driver' below (no OBS needed)"
                        .to_owned(),
                ),
            );
            return Box::new(NullSink);
        }
    }

    telemetry.set_sink_status("Waiting for camera", false, None);
    Box::new(NullSink)
}

fn report_no_camera(
    err: &CaptureError,
    output_cfg: &OutputConfig,
    telemetry: &SharedTelemetry,
) -> Box<dyn VirtualCamSink> {
    telemetry.set_dimensions(0, 0);
    telemetry.set_fps(0.0);
    telemetry.set_frame_time_us(0);

    let (label, note) = match err {
        CaptureError::NoCamera => ("No camera detected", None),
        CaptureError::Open(msg) => ("Camera unavailable", Some(msg.clone())),
        CaptureError::Read(_) => (
            "No camera detected",
            Some("Camera disconnected - click Refresh to reconnect".to_owned()),
        ),
    };
    telemetry.set_source_status(label, false, note);
    report_standby_sink(output_cfg, telemetry)
}

fn open_and_report_sink(
    output_cfg: &OutputConfig,
    width: u32,
    height: u32,
    fps: u32,
    telemetry: &SharedTelemetry,
) -> Box<dyn VirtualCamSink> {
    let (sink, hint) = output::open_output_sink(output_cfg, width, height, fps);
    telemetry.set_sink_status(sink.name(), sink.is_connected(), hint);
    sink
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubSource {
        w: u32,
        h: u32,
    }

    impl VideoSource for StubSource {
        fn name(&self) -> &str {
            "Stub Camera"
        }

        fn resolution(&self) -> (u32, u32) {
            (self.w, self.h)
        }

        fn fps(&self) -> u32 {
            60
        }

        fn read_frame_rgb(&mut self, dst: &mut PreallocatedFrame) -> Result<(), CaptureError> {
            dst.ensure_size(self.w, self.h);
            dst.as_mut_slice().fill(128);
            Ok(())
        }
    }

    #[test]
    fn runtime_reports_no_camera_and_exits_headless() {
        let mut cfg = AppConfig::default();
        cfg.output.enabled = false;
        let mut rt = RuntimeHandle::spawn_with_opener(cfg, Some(5), |_| Err(CaptureError::NoCamera));
        rt.wait();
        let snap = rt.telemetry().snapshot();
        assert_eq!(snap.frames_total, 0);
        assert!(!snap.camera_connected);
        assert_eq!(snap.source_label, "No camera detected");
        assert_eq!(snap.width, 0);
        assert_eq!(snap.height, 0);
        assert_eq!(snap.fps, 0.0);
    }

    #[test]
    fn runtime_processes_frames_from_stub_source() {
        let mut cfg = AppConfig::default();
        cfg.output.enabled = false;
        let mut rt = RuntimeHandle::spawn_with_opener(cfg, Some(5), |_| {
            Ok(Box::new(StubSource { w: 4, h: 4 }))
        });
        rt.wait();
        let snap = rt.telemetry().snapshot();
        assert_eq!(snap.frames_total, 5);
        assert!(snap.camera_connected);
        assert_eq!(snap.width, 4);
        assert_eq!(snap.height, 4);
        assert!(snap.fps > 0.0);
    }
}
