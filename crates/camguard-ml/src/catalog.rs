/// Metadata for an open-source ONNX model used by CamGuard in Phases 2-3.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub approx_size_kb: u32,
    pub precision: &'static str,
    pub input_shape: &'static str,
    pub license: &'static str,
    pub sha256: Option<&'static str>,
    pub purpose: &'static str,
}

/// Verified open-source ONNX models for Phases 2 and 3.
pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "yunet_face_det",
        name: "YuNet Face Detector (2023mar)",
        filename: "face_detection_yunet_2023mar_int8.onnx",
        url: "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar_int8.onnx",
        approx_size_kb: 98,
        precision: "INT8",
        input_shape: "1x3xHxW (320x320)",
        license: "MIT",
        sha256: None,
        purpose: "Fast face bounding box + 5 keypoints for cropping face landmarks.",
    },
    ModelSpec {
        id: "mediapipe_face_landmarker",
        name: "MediaPipe Face Landmarker (478 pts)",
        filename: "face_landmarks_detector.onnx",
        url: "https://huggingface.co/senty-au/face_landmarks_detector-ONNX/resolve/main/onnx/model.onnx",
        approx_size_kb: 4800,
        precision: "FP32",
        input_shape: "1x256x256x3",
        license: "Apache-2.0",
        sha256: None,
        purpose: "478-point face & iris mesh for glasses, eye/iris, and lip ROIs.",
    },
    ModelSpec {
        id: "mediapipe_palm_det",
        name: "MediaPipe Palm Detector",
        filename: "palm_detection_mediapipe_2023feb_int8.onnx",
        url: "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb_int8.onnx",
        approx_size_kb: 1126,
        precision: "INT8",
        input_shape: "1x192x192x3",
        license: "Apache-2.0",
        sha256: None,
        purpose: "Fast palm/hand ROI localization.",
    },
    ModelSpec {
        id: "mediapipe_hand_pose",
        name: "MediaPipe Hand Landmarker (21 pts)",
        filename: "handpose_estimation_mediapipe_2023feb_int8.onnx",
        url: "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb_int8.onnx",
        approx_size_kb: 1137,
        precision: "INT8",
        input_shape: "1x224x224x3",
        license: "Apache-2.0",
        sha256: None,
        purpose: "21-keypoint finger & pen-tip ROI tracking.",
    },
    ModelSpec {
        id: "yolox_s_coco",
        name: "YOLOX-S Object Detector (COCO)",
        filename: "object_detection_yolox_2022nov_int8.onnx",
        url: "https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov_int8.onnx",
        approx_size_kb: 8868,
        precision: "INT8",
        input_shape: "1x3x640x640",
        license: "Apache-2.0",
        sha256: None,
        purpose: "Detects keyboard, laptop, tv/monitor, cell phone, and book (permissive Apache-2.0 alternative to AGPL YOLO11n).",
    },
    ModelSpec {
        id: "ppocrv3_en_det",
        name: "PP-OCRv3 EN Text Detector",
        filename: "text_detection_en_ppocrv3_2023may_int8.onnx",
        url: "https://huggingface.co/opencv/text_detection_ppocr/resolve/main/text_detection_en_ppocrv3_2023may_int8.onnx",
        approx_size_kb: 686,
        precision: "INT8",
        input_shape: "1x3xHxW",
        license: "Apache-2.0",
        sha256: None,
        purpose: "Ultra-fast Latin text region detector (DBNet) for Eco preset.",
    },
    ModelSpec {
        id: "ppocrv4_det",
        name: "PP-OCRv4 Multilingual Text Detector",
        filename: "ch_PP-OCRv4_det_infer.onnx",
        url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        approx_size_kb: 4639,
        precision: "FP32",
        input_shape: "1x3xHxW",
        license: "Apache-2.0",
        sha256: None,
        purpose: "Optional multilingual PP-OCRv4 text detector for Balanced / Max Privacy presets.",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalog_entries_are_unique_and_https() {
        let mut ids = HashSet::new();
        let mut filenames = HashSet::new();
        for spec in MODEL_CATALOG {
            assert!(ids.insert(spec.id), "duplicate model id: {}", spec.id);
            assert!(
                filenames.insert(spec.filename),
                "duplicate filename: {}",
                spec.filename
            );
            assert!(
                spec.url.starts_with("https://"),
                "non-HTTPS url for {}",
                spec.id
            );
            assert!(spec.approx_size_kb > 0);
        }
    }
}
