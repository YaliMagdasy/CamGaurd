use v4l::video::Output;
use v4l::{Device, FourCC};

use camguard_core::color;

use crate::output::{SinkError, VirtualCamSink};

/// Linux virtual camera output sink writing YUYV frames directly to a `v4l2loopback` device.
pub struct V4l2LoopbackSink {
    device: Device,
    width: u32,
    height: u32,
    yuyv_buf: Vec<u8>,
    label: String,
}

impl V4l2LoopbackSink {
    pub fn open(path: &str, width: u32, height: u32) -> Result<Self, SinkError> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) {
            return Err(SinkError::InvalidDimensions(format!(
                "v4l2loopback YUYV requires non-zero dimensions and even width, got {width}x{height}"
            )));
        }

        let device = Device::with_path(path).map_err(|e| SinkError::Io(e.to_string()))?;
        let mut fmt = Output::format(&device).map_err(|e| SinkError::Io(e.to_string()))?;
        fmt.width = width;
        fmt.height = height;
        fmt.fourcc = FourCC::new(b"YUYV");
        let applied = Output::set_format(&device, &fmt).map_err(|e| SinkError::Io(e.to_string()))?;

        let buf_len = (applied.width as usize) * (applied.height as usize) * 2;
        Ok(Self {
            device,
            width: applied.width,
            height: applied.height,
            yuyv_buf: vec![0u8; buf_len],
            label: format!("v4l2loopback ({path})"),
        })
    }
}

impl VirtualCamSink for V4l2LoopbackSink {
    fn name(&self) -> &str {
        &self.label
    }

    fn is_connected(&self) -> bool {
        true
    }

    fn write_frame_rgb(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        _timestamp_ns: u64,
    ) -> Result<(), SinkError> {
        if width != self.width || height != self.height {
            return Err(SinkError::InvalidDimensions(format!(
                "v4l2loopback configured for {}x{}, received {width}x{height}",
                self.width, self.height
            )));
        }

        color::rgb24_to_yuyv(rgb, width as usize, height as usize, &mut self.yuyv_buf)
            .map_err(|e| SinkError::InvalidDimensions(e.to_string()))?;

        let fd = self.device.handle().fd();
        let mut written = 0usize;
        let total = self.yuyv_buf.len();
        while written < total {
            let n = unsafe {
                libc::write(
                    fd,
                    self.yuyv_buf[written..].as_ptr().cast(),
                    total - written,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(SinkError::Io(err.to_string()));
            }
            if n == 0 {
                return Err(SinkError::Io("v4l2loopback write returned 0 bytes".to_owned()));
            }
            written += n as usize;
        }
        Ok(())
    }
}
