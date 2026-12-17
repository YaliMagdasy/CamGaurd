use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use camguard_core::roi::DetectionSnapshot;

/// Asynchronous ML inference worker scaffold (Thread 2 in Phases 2-3).
///
/// In Phase 1, `latest_detections()` returns an empty `DetectionSnapshot` without
/// spawning an ONNX Runtime session.
pub struct InferenceWorker {
    input_slot: Mutex<Vec<u8>>,
    latest: Mutex<DetectionSnapshot>,
    submitted_frames: AtomicU64,
}

impl InferenceWorker {
    pub fn new(max_input_bytes: usize) -> Self {
        Self {
            input_slot: Mutex::new(vec![0u8; max_input_bytes]),
            latest: Mutex::new(DetectionSnapshot::default()),
            submitted_frames: AtomicU64::new(0),
        }
    }

    /// Submit a downscaled RGB frame without blocking Thread 1.
    pub fn try_submit_frame(&self, rgb: &[u8]) {
        let Some(mut slot) = self.input_slot.try_lock() else {
            return;
        };
        if slot.len() < rgb.len() {
            slot.resize(rgb.len(), 0);
        }
        slot[..rgb.len()].copy_from_slice(rgb);
        self.submitted_frames.fetch_add(1, Ordering::Relaxed);
    }

    pub fn latest_detections(&self) -> DetectionSnapshot {
        self.latest.lock().clone()
    }
}
