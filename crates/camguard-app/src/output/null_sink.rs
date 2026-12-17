use crate::output::{SinkError, VirtualCamSink};

/// Preview-only fallback sink used when no virtual camera driver is installed or available.
pub struct NullSink;

impl VirtualCamSink for NullSink {
    fn name(&self) -> &str {
        "Preview Only (No Virtual Camera)"
    }

    fn is_connected(&self) -> bool {
        false
    }

    fn write_frame_rgb(
        &mut self,
        _rgb: &[u8],
        _width: u32,
        _height: u32,
        _timestamp_ns: u64,
    ) -> Result<(), SinkError> {
        Ok(())
    }
}
