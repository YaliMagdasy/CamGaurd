use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};
use nokhwa::Camera;

use camguard_core::frame::PreallocatedFrame;

use crate::capture::{CaptureError, VideoSource};

/// Physical webcam capture backed by `nokhwa` (MSMF on Windows, V4L2 on Linux).
pub struct NokhwaCameraSource {
    camera: Camera,
    label: String,
    width: u32,
    height: u32,
    fps: u32,
}

impl NokhwaCameraSource {
    pub fn open(index: u32, width: u32, height: u32, fps: u32) -> Result<Self, CaptureError> {
        let cam_index = CameraIndex::Index(index);
        let desired = CameraFormat::new(Resolution::new(width, height), FrameFormat::MJPEG, fps);
        let requested =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(desired));

        let mut camera = match Camera::new(cam_index.clone(), requested) {
            Ok(cam) => cam,
            Err(_) => {
                let fallback = RequestedFormat::new::<RgbFormat>(
                    RequestedFormatType::AbsoluteHighestFrameRate,
                );
                Camera::new(cam_index, fallback)
                    .map_err(|e| CaptureError::Open(e.to_string()))?
            }
        };

        camera
            .open_stream()
            .map_err(|e| CaptureError::Open(e.to_string()))?;

        let res = camera.resolution();
        let actual_w = res.width().max(2);
        let actual_h = res.height().max(2);
        let actual_fps = camera.frame_rate().max(1);
        let label = format!(
            "{} ({actual_w}x{actual_h}@{actual_fps})",
            camera.info().human_name()
        );

        Ok(Self {
            camera,
            label,
            width: actual_w,
            height: actual_h,
            fps: actual_fps,
        })
    }
}

impl VideoSource for NokhwaCameraSource {
    fn name(&self) -> &str {
        &self.label
    }

    fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn fps(&self) -> u32 {
        self.fps
    }

    fn read_frame_rgb(&mut self, dst: &mut PreallocatedFrame) -> Result<(), CaptureError> {
        dst.ensure_size(self.width, self.height);
        self.camera
            .write_frame_to_buffer::<RgbFormat>(dst.as_mut_slice())
            .map_err(|e| CaptureError::Read(e.to_string()))
    }
}
