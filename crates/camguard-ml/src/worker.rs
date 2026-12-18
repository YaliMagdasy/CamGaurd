use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::{self, JoinHandle};

use parking_lot::Mutex;

use camguard_core::roi::{DetectionSnapshot, NormRect, RoiKind, TrackedRoi};

#[cfg(feature = "ort-cpu")]
use crate::downloader;
#[cfg(feature = "ort-cpu")]
use crate::yunet::YuNetDetector;

const EMA_ALPHA: f32 = 0.55;
const HOLD_TICKS: u32 = 8;

struct PendingFrame {
    rgb: Vec<u8>,
    width: u32,
    height: u32,
    target_w: u32,
    target_h: u32,
    has_data: bool,
    generation: u64,
}

struct SharedState {
    pending: PendingFrame,
    stop: bool,
}

/// Asynchronous ML inference worker (Thread 2) running YuNet face & 5-keypoint detection.
pub struct InferenceWorker {
    shared: Arc<(StdMutex<SharedState>, Condvar)>,
    latest: Arc<Mutex<DetectionSnapshot>>,
    status: Arc<Mutex<String>>,
    clear_req: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl InferenceWorker {
    /// Spawn the background ML worker thread, downloading YuNet to `model_dir` on first run.
    pub fn spawn(model_dir: PathBuf) -> Self {
        let shared = Arc::new((
            StdMutex::new(SharedState {
                pending: PendingFrame {
                    rgb: Vec::new(),
                    width: 0,
                    height: 0,
                    target_w: 320,
                    target_h: 320,
                    has_data: false,
                    generation: 0,
                },
                stop: false,
            }),
            Condvar::new(),
        ));
        let latest = Arc::new(Mutex::new(DetectionSnapshot::default()));
        let status = Arc::new(Mutex::new("Initializing AI...".to_owned()));
        let clear_req = Arc::new(AtomicBool::new(false));

        let shared_t = Arc::clone(&shared);
        let latest_t = Arc::clone(&latest);
        let status_t = Arc::clone(&status);
        let clear_t = Arc::clone(&clear_req);

        let thread = thread::Builder::new()
            .name("camguard-ml".to_owned())
            .spawn(move || {
                run_worker_loop(model_dir, shared_t, latest_t, status_t, clear_t);
            })
            .expect("failed to spawn camguard-ml thread");

        Self {
            shared,
            latest,
            status,
            clear_req,
            thread: Some(thread),
        }
    }

    /// Create an inactive ML worker without spawning threads or touching disk/network (for tests).
    pub fn new_disabled() -> Self {
        Self {
            shared: Arc::new((
                StdMutex::new(SharedState {
                    pending: PendingFrame {
                        rgb: Vec::new(),
                        width: 0,
                        height: 0,
                        target_w: 320,
                        target_h: 320,
                        has_data: false,
                        generation: 0,
                    },
                    stop: true,
                }),
                Condvar::new(),
            )),
            latest: Arc::new(Mutex::new(DetectionSnapshot::default())),
            status: Arc::new(Mutex::new(String::new())),
            clear_req: Arc::new(AtomicBool::new(false)),
            thread: None,
        }
    }

    /// Submit an RGB24 frame for async inference without ever blocking Thread 1.
    pub fn try_submit_frame(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        target_w: u32,
        target_h: u32,
    ) {
        if self.thread.is_none() || width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize) * (height as usize) * 3;
        if rgb.len() != expected {
            return;
        }

        let (lock, cvar) = &*self.shared;
        let Ok(mut guard) = lock.try_lock() else {
            return;
        };
        if guard.pending.rgb.len() != expected {
            guard.pending.rgb.resize(expected, 0);
        }
        guard.pending.rgb.copy_from_slice(rgb);
        guard.pending.width = width;
        guard.pending.height = height;
        guard.pending.target_w = target_w;
        guard.pending.target_h = target_h;
        guard.pending.has_data = true;
        cvar.notify_one();
    }

    /// Clear published detections (used when paused, camera disconnected, or face filters are off).
    pub fn clear_detections(&self) {
        self.clear_req.store(true, Ordering::Release);
        let (lock, _) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending.has_data = false;
            guard.pending.generation = guard.pending.generation.wrapping_add(1);
        }
        let mut latest = self.latest.lock();
        latest.rois.clear();
        latest.sequence = latest.sequence.wrapping_add(1);
    }

    pub fn latest_detections(&self) -> DetectionSnapshot {
        self.latest.lock().clone()
    }

    pub fn status(&self) -> String {
        self.status.lock().clone()
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.stop = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn smooth_rois(
    prev: &[TrackedRoi],
    detected: &[TrackedRoi],
    missed_ticks: &mut u32,
) -> Vec<TrackedRoi> {
    if detected.is_empty() {
        *missed_ticks = missed_ticks.saturating_add(1);
        if *missed_ticks <= HOLD_TICKS {
            return prev
                .iter()
                .map(|r| {
                    let mut out = *r;
                    out.age_frames = out.age_frames.saturating_add(1);
                    out
                })
                .collect();
        }
        return Vec::new();
    }

    *missed_ticks = 0;
    let mut out = Vec::with_capacity(detected.len());
    for det in detected {
        if let Some(old) = prev.iter().find(|p| p.id == det.id && p.kind == det.kind) {
            let inv = 1.0 - EMA_ALPHA;
            let rect = NormRect::new(
                old.rect.x * inv + det.rect.x * EMA_ALPHA,
                old.rect.y * inv + det.rect.y * EMA_ALPHA,
                old.rect.w * inv + det.rect.w * EMA_ALPHA,
                old.rect.h * inv + det.rect.h * EMA_ALPHA,
            );
            out.push(TrackedRoi {
                id: det.id,
                kind: det.kind,
                rect,
                vx: rect.x - old.rect.x,
                vy: rect.y - old.rect.y,
                confidence: det.confidence,
                age_frames: old.age_frames.saturating_add(1),
            });
        } else {
            out.push(*det);
        }
    }
    out
}

fn set_status(status: &Arc<Mutex<String>>, msg: &str) {
    *status.lock() = msg.to_owned();
}

#[cfg(feature = "ort-cpu")]
fn run_worker_loop(
    model_dir: PathBuf,
    shared: Arc<(StdMutex<SharedState>, Condvar)>,
    latest: Arc<Mutex<DetectionSnapshot>>,
    status: Arc<Mutex<String>>,
    clear_req: Arc<AtomicBool>,
) {
    if downloader::find_existing_onnxruntime(&model_dir).is_none() {
        set_status(&status, "Downloading ONNX Runtime (one-time)...");
    }
    let ort_lib_path = match downloader::ensure_onnxruntime(&model_dir) {
        Ok(p) => p,
        Err(err) => {
            let msg = format!("ONNX Runtime error: {err}");
            tracing::warn!("{msg}");
            set_status(&status, &msg);
            return;
        }
    };

    set_status(&status, "Downloading YuNet (98 KB)...");
    let model_path = match downloader::ensure_yunet(&model_dir) {
        Ok(p) => p,
        Err(err) => {
            let msg = format!("YuNet error: {err}");
            tracing::warn!("{msg}");
            set_status(&status, &msg);
            return;
        }
    };

    set_status(&status, "Loading YuNet...");
    let mut detector = match YuNetDetector::load(&model_path, &ort_lib_path) {
        Ok(d) => d,
        Err(err) => {
            let msg = format!("YuNet error: {err}");
            tracing::warn!("{msg}");
            set_status(&status, &msg);
            return;
        }
    };

    set_status(&status, "YuNet Ready");

    let mut local_rgb = Vec::new();
    let mut smoothed: Vec<TrackedRoi> = Vec::new();
    let mut missed_ticks = 0u32;
    let mut seq = 0u64;
    let (lock, cvar) = &*shared;

    loop {
        let (w, h, tw, th, gen) = {
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(_) => break,
            };
            while !guard.stop && !guard.pending.has_data {
                guard = match cvar.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.stop {
                break;
            }
            let len = guard.pending.rgb.len();
            if local_rgb.len() != len {
                local_rgb.resize(len, 0);
            }
            local_rgb.copy_from_slice(&guard.pending.rgb);
            guard.pending.has_data = false;
            (
                guard.pending.width,
                guard.pending.height,
                guard.pending.target_w,
                guard.pending.target_h,
                guard.pending.generation,
            )
        };

        if clear_req.swap(false, Ordering::AcqRel) {
            smoothed.clear();
            missed_ticks = 0;
        }

        let detected = match detector.detect(&local_rgb, w, h, tw, th) {
            Ok(rois) => rois,
            Err(err) => {
                tracing::warn!(error = %err, "YuNet inference failed");
                continue;
            }
        };

        // Ignore stale detection if detections were cleared while inference was running.
        let stale = clear_req.load(Ordering::Acquire)
            || lock
                .lock()
                .map(|g| g.pending.generation != gen)
                .unwrap_or(true);
        if stale {
            smoothed.clear();
            missed_ticks = 0;
            continue;
        }

        smoothed = smooth_rois(&smoothed, &detected, &mut missed_ticks);
        seq = seq.wrapping_add(1);
        let mut out = latest.lock();
        out.sequence = seq;
        out.rois.clone_from(&smoothed);
    }
}

#[cfg(not(feature = "ort-cpu"))]
fn run_worker_loop(
    _model_dir: PathBuf,
    _shared: Arc<(StdMutex<SharedState>, Condvar)>,
    _latest: Arc<Mutex<DetectionSnapshot>>,
    status: Arc<Mutex<String>>,
    _clear_req: Arc<AtomicBool>,
) {
    set_status(&status, "ML disabled at build time");
}

#[allow(dead_code)]
fn _roi_kind_used(_k: RoiKind) {}
