use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Sender};

use camguard_core::config::{AppConfig, DefenseConfig, OutputConfig, PerformancePreset};
use camguard_core::frame::{FrameMeta, PreallocatedFrame, PreviewSlot, RoiScratchpad};
use camguard_core::pipeline::DefensePipeline;
use camguard_core::roi::DetectionSnapshot;
use camguard_core::telemetry::SharedTelemetry;

use crate::capture;
use crate::output::{self, null_sink::NullSink, VirtualCamSink};

/// Commands sent asynchronously from the UI or hotkey handler to Thread 1.
#[derive(Debug, Clone)]
pub enum RuntimeCommand {
    UpdateDefenses(DefenseConfig),
    SetPreset(PerformancePreset),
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
    thread: Option<JoinHandle<()>>,
}

impl RuntimeHandle {
    pub fn spawn(
        initial_config: AppConfig,
        force_test_pattern: bool,
        max_frames: Option<u64>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = unbounded();
        let paused = Arc::new(AtomicBool::new(initial_config.paused));
        let stop = Arc::new(AtomicBool::new(false));
        let preview = Arc::new(PreviewSlot::new());
        let telemetry = Arc::new(SharedTelemetry::new());
        telemetry.set_paused(initial_config.paused);

        let paused_t = Arc::clone(&paused);
        let stop_t = Arc::clone(&stop);
        let preview_t = Arc::clone(&preview);
        let telemetry_t = Arc::clone(&telemetry);

        let thread = thread::Builder::new()
            .name("camguard-rt".to_owned())
            .spawn(move || {
                run_realtime_loop(
                    initial_config,
                    force_test_pattern,
                    max_frames,
                    cmd_rx,
                    paused_t,
                    stop_t,
                    preview_t,
                    telemetry_t,
                );
            })
            .expect("failed to spawn camguard-rt thread");

        Self {
            cmd_tx,
            paused,
            stop,
            preview,
            telemetry,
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

#[allow(clippy::too_many_arguments)]
fn run_realtime_loop(
    mut config: AppConfig,
    force_test_pattern: bool,
    max_frames: Option<u64>,
    cmd_rx: crossbeam_channel::Receiver<RuntimeCommand>,
    paused: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    preview: Arc<PreviewSlot>,
    telemetry: Arc<SharedTelemetry>,
) {
    let (mut source, src_note) = capture::open_source(&config.camera, force_test_pattern);
    let (mut w, mut h) = source.resolution();
    let mut fps = source.fps();
    telemetry.set_dimensions(w, h);
    telemetry.set_source_label(source.name());
    if let Some(note) = src_note {
        tracing::info!("{note}");
    }

    let mut sink = open_and_report_sink(&config.output, w, h, fps, &telemetry);

    let mut frame = PreallocatedFrame::new(w, h);
    let mut scratch = RoiScratchpad::new((w as usize) * (h as usize) * 3 / 4);
    let mut pipeline = DefensePipeline::new();
    let empty_rois = DetectionSnapshot::default();

    let start_instant = Instant::now();
    let mut window_start = start_instant;
    let mut window_frames: u32 = 0;
    let mut ema_proc_us: f64 = 0.0;
    let mut seq: u64 = 0;

    while !stop.load(Ordering::Relaxed) {
        // 1. Drain UI/hotkey commands without blocking.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                RuntimeCommand::UpdateDefenses(defenses) => {
                    config.defenses = defenses;
                }
                RuntimeCommand::SetPreset(preset) => {
                    config.preset = preset;
                }
                RuntimeCommand::SetCameraSource(src_id) => {
                    config.camera.source = src_id;
                    let (new_src, _note) = capture::open_source(&config.camera, false);
                    let (nw, nh) = new_src.resolution();
                    let nfps = new_src.fps();
                    source = new_src;
                    telemetry.set_source_label(source.name());
                    if (nw, nh) != (w, h) || nfps != fps {
                        w = nw;
                        h = nh;
                        fps = nfps;
                        frame.ensure_size(w, h);
                        telemetry.set_dimensions(w, h);
                        // Drop old sink before reopening so shared memory isn't still held.
                        drop(sink);
                        sink = open_and_report_sink(&config.output, w, h, fps, &telemetry);
                    }
                }
                RuntimeCommand::ReconnectSink => {
                    drop(sink);
                    sink = open_and_report_sink(&config.output, w, h, fps, &telemetry);
                }
                RuntimeCommand::SetOutputEnabled(enabled) => {
                    config.output.enabled = enabled;
                    drop(sink);
                    sink = open_and_report_sink(&config.output, w, h, fps, &telemetry);
                }
            }
        }

        // 2. Capture frame into pre-allocated RGB24 buffer.
        if let Err(err) = source.read_frame_rgb(&mut frame) {
            tracing::warn!(error = %err, "Frame capture failed");
            telemetry.inc_frames_dropped();
            thread::sleep(Duration::from_millis(5));
            continue;
        }

        let (fw, fh) = (frame.width(), frame.height());
        if (fw, fh) != (w, h) {
            w = fw;
            h = fh;
            telemetry.set_dimensions(w, h);
            drop(sink);
            sink = open_and_report_sink(&config.output, w, h, fps, &telemetry);
        }

        let proc_start = Instant::now();
        seq = seq.wrapping_add(1);
        let timestamp_ns = start_instant.elapsed().as_nanos() as u64;
        let meta = FrameMeta {
            width: w,
            height: h,
            sequence: seq,
            timestamp_ns,
        };

        // 3. Apply defense pipeline (instant bypass if paused).
        let is_paused = paused.load(Ordering::Relaxed);
        pipeline.process(
            &mut frame,
            &meta,
            &empty_rois,
            &config.defenses,
            is_paused,
            &mut scratch,
        );

        // 4. Push to virtual camera sink (never blocks on UI).
        if sink.is_connected() {
            if let Err(err) = sink.write_frame_rgb(frame.as_slice(), w, h, timestamp_ns) {
                let msg = format!("Virtual camera write error ({err}) — switched to preview-only");
                tracing::warn!("{msg}");
                sink = Box::new(NullSink);
                telemetry.set_sink_status(sink.name(), false, Some(msg));
            }
        }

        // 5. Publish preview only when UI preview is open & visible.
        preview.try_publish_from_rgb(frame.as_slice(), w, h, seq);

        // 6. Update telemetry counters.
        let proc_us = proc_start.elapsed().as_micros() as f64;
        ema_proc_us = if ema_proc_us == 0.0 {
            proc_us
        } else {
            ema_proc_us * 0.85 + proc_us * 0.15
        };
        telemetry.set_frame_time_us(ema_proc_us.round() as u32);
        telemetry.inc_frames_total();

        window_frames += 1;
        let win_elapsed = window_start.elapsed();
        if win_elapsed >= Duration::from_millis(500) {
            let measured_fps = window_frames as f32 / win_elapsed.as_secs_f32();
            telemetry.set_fps(measured_fps);
            window_frames = 0;
            window_start = Instant::now();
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

    #[test]
    fn runtime_processes_five_test_pattern_frames() {
        let mut cfg = AppConfig::default();
        cfg.camera.fps = 60;
        let mut rt = RuntimeHandle::spawn(cfg, true, Some(5));
        rt.wait();
        let snap = rt.telemetry().snapshot();
        assert_eq!(snap.frames_total, 5);
        assert_eq!(snap.width, 1280);
        assert_eq!(snap.height, 720);
        assert!(snap.fps > 0.0);
    }
}
