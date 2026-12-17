pub mod null_sink;
#[cfg(target_os = "linux")]
pub mod v4l2_linux;
#[cfg(target_os = "windows")]
pub mod vcam_reg;
#[cfg(target_os = "windows")]
pub mod win_shm;

use thiserror::Error;

use camguard_core::config::OutputConfig;

/// Errors returned by virtual camera output backends.
#[derive(Debug, Error)]
pub enum SinkError {
    #[error("virtual camera driver not installed: {0}")]
    DriverNotInstalled(String),

    #[error("virtual camera output already in use: {0}")]
    AlreadyInUse(String),

    #[error("invalid frame dimensions: {0}")]
    InvalidDimensions(String),

    #[error("output sink I/O error: {0}")]
    Io(String),
}

/// Cross-platform virtual camera output sink.
pub trait VirtualCamSink: Send {
    fn name(&self) -> &str;
    fn is_connected(&self) -> bool;
    fn write_frame_rgb(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        timestamp_ns: u64,
    ) -> Result<(), SinkError>;
}

/// Open the platform virtual camera sink, falling back to `NullSink` with a user-facing hint.
pub fn open_output_sink(
    cfg: &OutputConfig,
    width: u32,
    height: u32,
    fps: u32,
) -> (Box<dyn VirtualCamSink>, Option<String>) {
    if !cfg.enabled {
        return (
            Box::new(null_sink::NullSink),
            Some("Virtual camera output disabled in config".to_owned()),
        );
    }

    #[cfg(target_os = "windows")]
    {
        use win_shm::{WinSharedMemSink, WinVirtualCamKind};

        match WinSharedMemSink::open(WinVirtualCamKind::CamGuard, width, height, fps) {
            Ok(sink) => return (Box::new(sink), None),
            Err(SinkError::AlreadyInUse(_)) => {
                let hint =
                    "CamGuard Virtual Camera is already in use by another instance (preview-only mode)"
                        .to_owned();
                tracing::warn!("{hint}");
                return (Box::new(null_sink::NullSink), Some(hint));
            }
            Err(SinkError::DriverNotInstalled(_)) => {
                // Fall back seamlessly to OBS Virtual Camera if the user already has OBS installed.
                if let Ok(obs_sink) = WinSharedMemSink::open(WinVirtualCamKind::Obs, width, height, fps)
                {
                    return (
                        Box::new(obs_sink),
                        Some("Using OBS Virtual Camera fallback (click 'Install Driver' for standalone CamGuard output)".to_owned()),
                    );
                }
            }
            Err(err) => {
                let hint = format!("CamGuard Virtual Camera unavailable ({err}) — preview-only mode");
                tracing::warn!("{hint}");
                return (Box::new(null_sink::NullSink), Some(hint));
            }
        }

        let hint =
            "CamGuard Virtual Camera not installed — click 'Install Driver' below (no OBS needed)"
                .to_owned();
        tracing::warn!("{hint}");
        (Box::new(null_sink::NullSink), Some(hint))
    }

    #[cfg(target_os = "linux")]
    {
        let _ = fps;
        match v4l2_linux::V4l2LoopbackSink::open(&cfg.linux_device, width, height) {
            Ok(sink) => (Box::new(sink), None),
            Err(err) => {
                let hint = format!(
                    "v4l2loopback unavailable at {} ({err}). Run: sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=\"CamGuard\" exclusive_caps=1",
                    cfg.linux_device
                );
                tracing::warn!("{hint}");
                (Box::new(null_sink::NullSink), Some(hint))
            }
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (width, height, fps);
        (
            Box::new(null_sink::NullSink),
            Some("Virtual camera output is only supported on Windows and Linux".to_owned()),
        )
    }
}
