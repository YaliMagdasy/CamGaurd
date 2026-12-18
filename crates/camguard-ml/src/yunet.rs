use camguard_core::roi::{NormRect, RoiKind, TrackedRoi};

/// Decoded face bounding box and 5 facial keypoints from YuNet.
///
/// Keypoint order matches OpenCV `FaceDetectorYN`:
/// `[0]` right eye, `[1]` left eye, `[2]` nose tip, `[3]` right mouth corner, `[4]` left mouth corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YuNetFace {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub kps: [(f32, f32); 5],
    pub score: f32,
}

/// Bilinear-resize an RGB24 frame with aspect-preserving top-left letterboxing into a planar
/// BGR `f32` (`0.0..=255.0`) NCHW canvas `[1, 3, canvas_h, canvas_w]`.
///
/// Returns `(scaled_w, scaled_h)` of the active image content inside the canvas.
pub fn preprocess_rgb_letterbox_bgr_nchw(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
    dst: &mut Vec<f32>,
) -> (u32, u32) {
    let mut x_lut = Vec::new();
    preprocess_rgb_letterbox_bgr_nchw_with_lut(rgb, src_w, src_h, canvas_w, canvas_h, dst, &mut x_lut)
}

/// Same as [`preprocess_rgb_letterbox_bgr_nchw`], reusing a precomputed horizontal lookup table
/// and only zeroing the letterbox padding strips instead of the full canvas.
pub fn preprocess_rgb_letterbox_bgr_nchw_with_lut(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
    dst: &mut Vec<f32>,
    x_lut: &mut Vec<(usize, usize, f32, f32)>,
) -> (u32, u32) {
    let cw = canvas_w as usize;
    let ch = canvas_h as usize;
    let plane = cw * ch;
    let total = 3 * plane;
    if dst.len() != total {
        dst.resize(total, 0.0);
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    if sw == 0 || sh == 0 || cw == 0 || ch == 0 || rgb.len() != sw * sh * 3 {
        dst.fill(0.0);
        return (1, 1);
    }

    let scale = (canvas_w as f32 / src_w as f32).min(canvas_h as f32 / src_h as f32);
    let scaled_w = ((src_w as f32) * scale)
        .round()
        .clamp(1.0, canvas_w as f32) as usize;
    let scaled_h = ((src_h as f32) * scale)
        .round()
        .clamp(1.0, canvas_h as f32) as usize;

    let (b_plane, rest) = dst.split_at_mut(plane);
    let (g_plane, r_plane) = rest.split_at_mut(plane);

    let x_ratio = sw as f32 / scaled_w as f32;
    let y_ratio = sh as f32 / scaled_h as f32;

    if x_lut.len() != scaled_w {
        x_lut.clear();
        x_lut.reserve(scaled_w);
        for dx in 0..scaled_w {
            let sx_f = ((dx as f32 + 0.5) * x_ratio - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx_f.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx_f - x0 as f32;
            let inv_fx = 1.0 - fx;
            x_lut.push((x0 * 3, x1 * 3, fx, inv_fx));
        }
    }

    let src_stride = sw * 3;
    for dy in 0..scaled_h {
        let sy_f = ((dy as f32 + 0.5) * y_ratio - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy_f - y0 as f32;
        let inv_fy = 1.0 - fy;

        let dst_row = dy * cw;
        let row0 = &rgb[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &rgb[y1 * src_stride..(y1 + 1) * src_stride];

        for (dx, &(o0, o1, fx, inv_fx)) in x_lut.iter().enumerate() {
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;

            let r = row0[o0] as f32 * w00
                + row0[o1] as f32 * w10
                + row1[o0] as f32 * w01
                + row1[o1] as f32 * w11;
            let g = row0[o0 + 1] as f32 * w00
                + row0[o1 + 1] as f32 * w10
                + row1[o0 + 1] as f32 * w01
                + row1[o1 + 1] as f32 * w11;
            let b = row0[o0 + 2] as f32 * w00
                + row0[o1 + 2] as f32 * w10
                + row1[o0 + 2] as f32 * w01
                + row1[o1 + 2] as f32 * w11;

            let out_idx = dst_row + dx;
            b_plane[out_idx] = b;
            g_plane[out_idx] = g;
            r_plane[out_idx] = r;
        }

        if scaled_w < cw {
            let pad_start = dst_row + scaled_w;
            let pad_end = dst_row + cw;
            b_plane[pad_start..pad_end].fill(0.0);
            g_plane[pad_start..pad_end].fill(0.0);
            r_plane[pad_start..pad_end].fill(0.0);
        }
    }

    if scaled_h < ch {
        let pad_start = scaled_h * cw;
        b_plane[pad_start..plane].fill(0.0);
        g_plane[pad_start..plane].fill(0.0);
        r_plane[pad_start..plane].fill(0.0);
    }

    (scaled_w as u32, scaled_h as u32)
}

/// Decode one YuNet feature-map stride (`8`, `16`, or `32`) into face candidates.
#[allow(clippy::too_many_arguments)]
pub fn decode_stride_outputs(
    stride: u32,
    pad_w: u32,
    pad_h: u32,
    cls: &[f32],
    obj: &[f32],
    bbox: &[f32],
    kps: &[f32],
    score_thresh: f32,
    out: &mut Vec<YuNetFace>,
) {
    if stride == 0 {
        return;
    }
    let cols = pad_w / stride;
    let rows = pad_h / stride;
    let count = (cols as usize) * (rows as usize);
    if cls.len() < count || obj.len() < count || bbox.len() < count * 4 || kps.len() < count * 10 {
        return;
    }

    let stride_f = stride as f32;
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as usize;
            let cls_s = cls[idx].clamp(0.0, 1.0);
            let obj_s = obj[idx].clamp(0.0, 1.0);
            let score = (cls_s * obj_s).sqrt();
            if score < score_thresh {
                continue;
            }

            let b_off = idx * 4;
            let cx = (c as f32 + bbox[b_off]) * stride_f;
            let cy = (r as f32 + bbox[b_off + 1]) * stride_f;
            let bw = bbox[b_off + 2].exp() * stride_f;
            let bh = bbox[b_off + 3].exp() * stride_f;
            let x = cx - bw * 0.5;
            let y = cy - bh * 0.5;

            let k_off = idx * 10;
            let mut landmarks = [(0.0f32, 0.0f32); 5];
            for (n, pt) in landmarks.iter_mut().enumerate() {
                let kx = (c as f32 + kps[k_off + n * 2]) * stride_f;
                let ky = (r as f32 + kps[k_off + n * 2 + 1]) * stride_f;
                *pt = (kx, ky);
            }

            out.push(YuNetFace {
                x,
                y,
                w: bw,
                h: bh,
                kps: landmarks,
                score,
            });
        }
    }
}

fn face_iou(a: &YuNetFace, b: &YuNetFace) -> f32 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.w).min(b.x + b.w);
    let y1 = (a.y + a.h).min(b.y + b.h);
    let inter_w = (x1 - x0).max(0.0);
    let inter_h = (y1 - y0).max(0.0);
    let inter = inter_w * inter_h;
    let union = (a.w.max(0.0) * a.h.max(0.0)) + (b.w.max(0.0) * b.h.max(0.0)) - inter;
    if union <= 1e-6 {
        0.0
    } else {
        inter / union
    }
}

/// Apply greedy Non-Maximum Suppression to decoded YuNet faces.
pub fn nms_faces(mut faces: Vec<YuNetFace>, iou_thresh: f32) -> Vec<YuNetFace> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep = Vec::new();
    for candidate in faces {
        if keep
            .iter()
            .all(|kept| face_iou(kept, &candidate) <= iou_thresh)
        {
            keep.push(candidate);
        }
    }
    keep
}

/// Convert decoded YuNet faces (in `scaled_w x scaled_h` pixel coordinates) into normalized
/// `Glasses`, `RightEye`, `LeftEye`, and `Mouth` ROIs.
pub fn faces_to_rois(faces: &[YuNetFace], scaled_w: u32, scaled_h: u32) -> Vec<TrackedRoi> {
    if scaled_w == 0 || scaled_h == 0 {
        return Vec::new();
    }
    let sw = scaled_w as f32;
    let sh = scaled_h as f32;
    let mut rois = Vec::with_capacity(faces.len() * 4);

    for (face_idx, face) in faces.iter().enumerate() {
        let re = face.kps[0];
        let le = face.kps[1];
        let rcm = face.kps[3];
        let lcm = face.kps[4];

        let iod = ((le.0 - re.0).powi(2) + (le.1 - re.1).powi(2))
            .sqrt()
            .max(face.w * 0.25)
            .max(4.0);

        let id_base = (face_idx as u32) * 4;

        // Glasses / upper-face reflection zone centered between the eyes.
        let glasses_cx = (re.0 + le.0) * 0.5;
        let glasses_cy = (re.1 + le.1) * 0.5 + 0.06 * iod;
        let glasses_w = 1.85 * iod;
        let glasses_h = 0.62 * iod;
        rois.push(TrackedRoi {
            id: id_base + 1,
            kind: RoiKind::Glasses,
            rect: NormRect::new(
                (glasses_cx - glasses_w * 0.5) / sw,
                (glasses_cy - glasses_h * 0.5) / sh,
                glasses_w / sw,
                glasses_h / sh,
            ),
            vx: 0.0,
            vy: 0.0,
            confidence: face.score,
            age_frames: 1,
        });

        // Right eye ROI.
        let eye_w = 0.48 * iod;
        let eye_h = 0.30 * iod;
        rois.push(TrackedRoi {
            id: id_base + 2,
            kind: RoiKind::RightEye,
            rect: NormRect::new(
                (re.0 - eye_w * 0.5) / sw,
                (re.1 - eye_h * 0.5) / sh,
                eye_w / sw,
                eye_h / sh,
            ),
            vx: 0.0,
            vy: 0.0,
            confidence: face.score,
            age_frames: 1,
        });

        // Left eye ROI.
        rois.push(TrackedRoi {
            id: id_base + 3,
            kind: RoiKind::LeftEye,
            rect: NormRect::new(
                (le.0 - eye_w * 0.5) / sw,
                (le.1 - eye_h * 0.5) / sh,
                eye_w / sw,
                eye_h / sh,
            ),
            vx: 0.0,
            vy: 0.0,
            confidence: face.score,
            age_frames: 1,
        });

        // Mouth ROI for silent lip-reading defense.
        let mouth_cx = (rcm.0 + lcm.0) * 0.5;
        let mouth_cy = (rcm.1 + lcm.1) * 0.5;
        let mouth_dist = ((lcm.0 - rcm.0).powi(2) + (lcm.1 - rcm.1).powi(2)).sqrt();
        let mouth_w = mouth_dist.max(0.70 * iod) * 1.35;
        let mouth_h = 0.45 * iod;
        rois.push(TrackedRoi {
            id: id_base + 4,
            kind: RoiKind::Mouth,
            rect: NormRect::new(
                (mouth_cx - mouth_w * 0.5) / sw,
                (mouth_cy - mouth_h * 0.5) / sh,
                mouth_w / sw,
                mouth_h / sh,
            ),
            vx: 0.0,
            vy: 0.0,
            confidence: face.score,
            age_frames: 1,
        });
    }

    rois
}

#[cfg(feature = "ort-cpu")]
mod runtime {
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    use ort::environment::Environment;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::TensorRef;

    use super::{
        decode_stride_outputs, faces_to_rois, nms_faces,
        preprocess_rgb_letterbox_bgr_nchw_with_lut, YuNetFace,
    };
    use crate::onnx_shape::patch_yunet_input_shape;
    use crate::MlError;
    use camguard_core::config::ComputeDevice;
    use camguard_core::roi::TrackedRoi;

    static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

    #[cfg(target_os = "windows")]
    fn preload_directml_if_present(ort_lib_path: &Path) {
        use std::os::windows::ffi::OsStrExt;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut core::ffi::c_void;
        }

        let Some(dir) = ort_lib_path.parent() else {
            return;
        };
        let dml_path = dir.join("DirectML.dll");
        if !dml_path.is_file() {
            return;
        }
        let abs_path = if dml_path.is_absolute() {
            dml_path
        } else if let Ok(cwd) = std::env::current_dir() {
            cwd.join(dml_path)
        } else {
            dml_path
        };
        let wide: Vec<u16> = abs_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // Intentionally keep the HMODULE loaded for the lifetime of the process so
        // onnxruntime.dll resolves DirectML.dll to this modern copy instead of System32's v1.0.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            tracing::warn!(
                path = %abs_path.display(),
                error = %std::io::Error::last_os_error(),
                "Failed to preload DirectML.dll"
            );
        } else {
            tracing::info!(path = %abs_path.display(), "Preloaded DirectML.dll");
        }
    }

    fn shared_ort_env(ort_lib_path: &Path) -> Result<&'static Environment, MlError> {
        let res = ORT_ENV.get_or_init(|| {
            #[cfg(target_os = "windows")]
            preload_directml_if_present(ort_lib_path);

            ort::init_from(ort_lib_path)
                .map_err(|e| {
                    format!(
                        "failed to load ONNX Runtime from {}: {e}",
                        ort_lib_path.display()
                    )
                })?
                .build()
                .map_err(|e| format!("ort environment init failed: {e}"))
        });
        match res {
            Ok(env) => Ok(env),
            Err(msg) => Err(MlError::Runtime(msg.clone())),
        }
    }

    #[derive(Debug, Clone)]
    enum ActiveBackend {
        Cpu,
        DirectMl,
        CpuFallback(String),
    }

    fn round_dims_32(target_w: u32, target_h: u32) -> (u32, u32) {
        let w = target_w.max(160).div_ceil(32) * 32;
        let h = target_h.max(128).div_ceil(32) * 32;
        (w, h)
    }

    fn build_base_builder(env: &Environment) -> Result<ort::session::builder::SessionBuilder, MlError> {
        Session::builder(env)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_intra_op_spinning(false)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_inter_op_spinning(false)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| MlError::Runtime(e.to_string()))
    }

    fn build_cpu_session(env: &Environment, model_bytes: &[u8]) -> Result<Session, MlError> {
        build_base_builder(env)?
            .commit_from_memory(model_bytes)
            .map_err(|e| MlError::Runtime(e.to_string()))
    }

    #[cfg(all(target_os = "windows", feature = "directml"))]
    fn build_directml_session(env: &Environment, model_bytes: &[u8]) -> Result<Session, MlError> {
        use ort::ep::directml::{DeviceFilter, PerformancePreference};

        let first = (|| -> Result<Session, MlError> {
            let ep = ort::ep::DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .with_device_filter(DeviceFilter::Gpu)
                .build()
                .error_on_failure();
            build_base_builder(env)?
                .with_memory_pattern(false)
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .with_execution_providers([ep])
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .commit_from_memory(model_bytes)
                .map_err(|e| MlError::Runtime(e.to_string()))
        })();

        if first.is_ok() {
            return first;
        }
        let first_err = first.err().unwrap();
        tracing::warn!(
            error = %first_err,
            "DirectML HighPerformance GPU selection failed; retrying with device_id=0"
        );

        let ep0 = ort::ep::DirectML::default()
            .with_device_id(0)
            .build()
            .error_on_failure();
        build_base_builder(env)?
            .with_memory_pattern(false)
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .with_execution_providers([ep0])
            .map_err(|e| MlError::Runtime(e.to_string()))?
            .commit_from_memory(model_bytes)
            .map_err(|e| MlError::Runtime(e.to_string()))
    }

    /// ONNX Runtime wrapper around OpenCV YuNet (`face_detection_yunet_2023mar.onnx`)
    /// with dynamic input shape patching, zero-spin CPU execution, and optional DirectML GPU offload.
    pub struct YuNetDetector {
        model_bytes: Vec<u8>,
        ort_lib_path: PathBuf,
        session: Option<Session>,
        input_name: String,
        active_dims: (u32, u32),
        requested_device: ComputeDevice,
        active_backend: ActiveBackend,
        input_buf: Vec<f32>,
        x_lut: Vec<(usize, usize, f32, f32)>,
        last_src_dims: (u32, u32),
    }

    impl YuNetDetector {
        pub fn load(
            model_path: &Path,
            ort_lib_path: &Path,
            initial_device: ComputeDevice,
            initial_w: u32,
            initial_h: u32,
        ) -> Result<Self, MlError> {
            let model_bytes = std::fs::read(model_path)?;
            let _ = shared_ort_env(ort_lib_path)?;

            let mut det = Self {
                model_bytes,
                ort_lib_path: ort_lib_path.to_path_buf(),
                session: None,
                input_name: "input".to_owned(),
                active_dims: (0, 0),
                requested_device: initial_device,
                active_backend: ActiveBackend::Cpu,
                input_buf: Vec::new(),
                x_lut: Vec::new(),
                last_src_dims: (0, 0),
            };
            let (pad_w, pad_h) = round_dims_32(initial_w, initial_h);
            det.build_session(pad_w, pad_h, initial_device)?;
            Ok(det)
        }

        pub fn backend_label(&self) -> String {
            let (w, h) = self.active_dims;
            match &self.active_backend {
                ActiveBackend::Cpu => format!("YuNet · CPU {w}x{h}"),
                ActiveBackend::DirectMl => format!("YuNet · GPU (DirectML) {w}x{h}"),
                ActiveBackend::CpuFallback(reason) => {
                    tracing::debug!(reason = %reason, "Running on CPU fallback");
                    format!("YuNet · CPU fallback {w}x{h}")
                }
            }
        }

        pub fn ensure_backend(
            &mut self,
            target_w: u32,
            target_h: u32,
            device: ComputeDevice,
        ) -> Result<bool, MlError> {
            let (pad_w, pad_h) = round_dims_32(target_w, target_h);
            if self.session.is_some()
                && (pad_w, pad_h) == self.active_dims
                && device == self.requested_device
            {
                return Ok(false);
            }
            self.build_session(pad_w, pad_h, device)?;
            Ok(true)
        }

        fn build_session(
            &mut self,
            pad_w: u32,
            pad_h: u32,
            want_device: ComputeDevice,
        ) -> Result<(), MlError> {
            let env = shared_ort_env(&self.ort_lib_path)?;
            let patched = patch_yunet_input_shape(&self.model_bytes, pad_w, pad_h)?;

            // Drop the previous session first to release GPU/CPU buffers cleanly.
            self.session = None;

            let (session, backend) = match want_device {
                ComputeDevice::Cpu => (build_cpu_session(env, &patched)?, ActiveBackend::Cpu),
                ComputeDevice::Gpu => {
                    #[cfg(all(target_os = "windows", feature = "directml"))]
                    {
                        match build_directml_session(env, &patched) {
                            Ok(s) => (s, ActiveBackend::DirectMl),
                            Err(err) => {
                                let msg = err.to_string();
                                tracing::warn!(
                                    error = %msg,
                                    "DirectML unavailable; falling back to CPU"
                                );
                                (
                                    build_cpu_session(env, &patched)?,
                                    ActiveBackend::CpuFallback(msg),
                                )
                            }
                        }
                    }
                    #[cfg(not(all(target_os = "windows", feature = "directml")))]
                    {
                        (
                            build_cpu_session(env, &patched)?,
                            ActiveBackend::CpuFallback("DirectML is Windows-only".to_owned()),
                        )
                    }
                }
            };

            if let Some(input) = session.inputs().first() {
                self.input_name = input.name().to_owned();
            }

            self.active_dims = (pad_w, pad_h);
            self.requested_device = want_device;
            self.active_backend = backend;
            self.x_lut.clear();
            self.last_src_dims = (0, 0);
            self.session = Some(session);

            tracing::info!(backend = %self.backend_label(), "YuNet session initialized");
            Ok(())
        }

        pub fn detect(
            &mut self,
            rgb: &[u8],
            src_w: u32,
            src_h: u32,
            target_w: u32,
            target_h: u32,
            device: ComputeDevice,
        ) -> Result<(Vec<TrackedRoi>, bool), MlError> {
            if src_w == 0 || src_h == 0 || rgb.len() != (src_w as usize) * (src_h as usize) * 3 {
                return Ok((Vec::new(), false));
            }

            let switched = self.ensure_backend(target_w, target_h, device)?;
            let (pad_w, pad_h) = self.active_dims;
            if self.last_src_dims != (src_w, src_h) {
                self.x_lut.clear();
                self.last_src_dims = (src_w, src_h);
            }

            let (scaled_w, scaled_h) = preprocess_rgb_letterbox_bgr_nchw_with_lut(
                rgb,
                src_w,
                src_h,
                pad_w,
                pad_h,
                &mut self.input_buf,
                &mut self.x_lut,
            );

            let input_tensor = TensorRef::from_array_view((
                [1usize, 3, pad_h as usize, pad_w as usize],
                self.input_buf.as_slice(),
            ))
            .map_err(|e| MlError::Runtime(e.to_string()))?;

            let session = self
                .session
                .as_mut()
                .ok_or_else(|| MlError::Runtime("YuNet session not initialized".to_owned()))?;

            let outputs = session
                .run(ort::inputs![self.input_name.as_str() => input_tensor])
                .map_err(|e| MlError::Runtime(e.to_string()))?;

            let mut candidates: Vec<YuNetFace> = Vec::new();
            for stride in [8u32, 16, 32] {
                let cls_name = format!("cls_{stride}");
                let obj_name = format!("obj_{stride}");
                let bbox_name = format!("bbox_{stride}");
                let kps_name = format!("kps_{stride}");

                let Some(cls_val) = outputs.get(cls_name.as_str()) else {
                    continue;
                };
                let Some(obj_val) = outputs.get(obj_name.as_str()) else {
                    continue;
                };
                let Some(bbox_val) = outputs.get(bbox_name.as_str()) else {
                    continue;
                };
                let Some(kps_val) = outputs.get(kps_name.as_str()) else {
                    continue;
                };

                let (_, cls_data) = cls_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, obj_data) = obj_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, bbox_data) = bbox_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MlError::Runtime(e.to_string()))?;
                let (_, kps_data) = kps_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| MlError::Runtime(e.to_string()))?;

                decode_stride_outputs(
                    stride,
                    pad_w,
                    pad_h,
                    cls_data,
                    obj_data,
                    bbox_data,
                    kps_data,
                    0.60,
                    &mut candidates,
                );
            }

            let faces = nms_faces(candidates, 0.30);
            Ok((faces_to_rois(&faces, scaled_w, scaled_h), switched))
        }
    }
}

#[cfg(feature = "ort-cpu")]
pub use runtime::YuNetDetector;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_letterbox_preserves_aspect_and_bgr_order() {
        // 4x2 uniform RGB=(10, 20, 30) into 4x4 canvas -> scaled_w=4, scaled_h=2, bottom 2 rows 0.0
        let mut rgb = Vec::with_capacity(4 * 2 * 3);
        for _ in 0..(4 * 2) {
            rgb.extend_from_slice(&[10, 20, 30]);
        }
        let mut dst = Vec::new();
        let (sw, sh) = preprocess_rgb_letterbox_bgr_nchw(&rgb, 4, 2, 4, 4, &mut dst);
        assert_eq!((sw, sh), (4, 2));
        assert_eq!(dst.len(), 3 * 4 * 4);

        let plane = 16;
        // Top-left pixel (0,0): B=30, G=20, R=10
        assert!((dst[0] - 30.0).abs() < 1e-3);
        assert!((dst[plane] - 20.0).abs() < 1e-3);
        assert!((dst[2 * plane] - 10.0).abs() < 1e-3);
        // Bottom padded row (y=3, x=0): 0.0
        assert_eq!(dst[3 * 4], 0.0);
        assert_eq!(dst[plane + 3 * 4], 0.0);
        assert_eq!(dst[2 * plane + 3 * 4], 0.0);
    }

    #[test]
    fn decode_and_nms_recovers_face_and_five_keypoints() {
        let stride = 8u32;
        let pad_w = 16u32;
        let pad_h = 16u32; // 2x2 grid = 4 cells
        let mut cls = vec![0.0f32; 4];
        let mut obj = vec![0.0f32; 4];
        let mut bbox = vec![0.0f32; 4 * 4];
        let mut kps = vec![0.0f32; 4 * 10];

        // Cell (r=1, c=1) -> idx = 3
        cls[3] = 0.81;
        obj[3] = 1.00; // sqrt(0.81) = 0.90
        bbox[3 * 4] = 0.5; // cx = (1 + 0.5) * 8 = 12
        bbox[3 * 4 + 1] = 0.25; // cy = (1 + 0.25) * 8 = 10
        bbox[3 * 4 + 2] = (16.0f32 / 8.0).ln(); // bw = 16
        bbox[3 * 4 + 3] = (24.0f32 / 8.0).ln(); // bh = 24
        kps[3 * 10] = 0.0; // re.x = 8
        kps[3 * 10 + 1] = 0.0; // re.y = 8
        kps[3 * 10 + 2] = 1.0; // le.x = 16
        kps[3 * 10 + 3] = 0.0; // le.y = 8

        // Lower-scoring duplicate at idx=2 overlapping heavily
        cls[2] = 0.64;
        obj[2] = 0.64;
        bbox[2 * 4] = 1.5; // cx = (0 + 1.5) * 8 = 12
        bbox[2 * 4 + 1] = 0.25; // cy = 10
        bbox[2 * 4 + 2] = (16.0f32 / 8.0).ln();
        bbox[2 * 4 + 3] = (24.0f32 / 8.0).ln();

        let mut raw = Vec::new();
        decode_stride_outputs(stride, pad_w, pad_h, &cls, &obj, &bbox, &kps, 0.6, &mut raw);
        assert_eq!(raw.len(), 2);

        let kept = nms_faces(raw, 0.3);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].score - 0.9).abs() < 1e-4);
        assert!((kept[0].x - 4.0).abs() < 1e-4);
        assert!((kept[0].y - (-2.0)).abs() < 1e-4);
        assert!((kept[0].w - 16.0).abs() < 1e-4);
        assert!((kept[0].h - 24.0).abs() < 1e-4);
        assert!((kept[0].kps[0].0 - 8.0).abs() < 1e-4);
        assert!((kept[0].kps[1].0 - 16.0).abs() < 1e-4);
    }

    #[test]
    fn faces_to_rois_builds_glasses_eyes_and_mouth_boxes() {
        let face = YuNetFace {
            x: 100.0,
            y: 40.0,
            w: 120.0,
            h: 150.0,
            kps: [
                (130.0, 90.0),  // right eye
                (190.0, 90.0),  // left eye -> iod = 60
                (160.0, 120.0), // nose
                (140.0, 150.0), // right mouth
                (180.0, 150.0), // left mouth
            ],
            score: 0.95,
        };
        let rois = faces_to_rois(&[face], 320, 180);
        assert_eq!(rois.len(), 4);
        assert_eq!(rois[0].kind, RoiKind::Glasses);
        assert_eq!(rois[1].kind, RoiKind::RightEye);
        assert_eq!(rois[2].kind, RoiKind::LeftEye);
        assert_eq!(rois[3].kind, RoiKind::Mouth);

        let (gx, gy, gw, gh) = rois[0].rect.to_pixel_rect(1280, 720);
        assert!(gw > 0 && gh > 0);
        assert!(gx < 1280 && gy < 720);
    }
}
