use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::defenses::DefenseId;
use crate::CoreError;

/// Filter strength for an individual defense module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Intensity {
    Low,
    #[default]
    Medium,
    High,
}

impl Intensity {
    pub const ALL: [Intensity; 3] = [Intensity::Low, Intensity::Medium, Intensity::High];

    pub fn priority_label(self) -> &'static str {
        match self {
            Intensity::Low => "1",
            Intensity::Medium => "2",
            Intensity::High => "3",
        }
    }

    pub fn priority_tooltip(self) -> &'static str {
        match self {
            Intensity::Low => "Priority 1 (lowest - fewer resources)",
            Intensity::Medium => "Priority 2 (balanced)",
            Intensity::High => "Priority 3 (highest - more resources)",
        }
    }
}

/// CPU/latency preset controlling ML inference stride and input resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PerformancePreset {
    Eco,
    #[default]
    Balanced,
    MaxPrivacy,
}

impl PerformancePreset {
    pub const ALL: [PerformancePreset; 3] = [
        PerformancePreset::Eco,
        PerformancePreset::Balanced,
        PerformancePreset::MaxPrivacy,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PerformancePreset::Eco => "Eco (Weak PC)",
            PerformancePreset::Balanced => "Balanced",
            PerformancePreset::MaxPrivacy => "Max Privacy",
        }
    }

    /// Run ML inference every N frames in Thread 2 (Phases 2-3).
    pub fn inference_stride(self) -> u32 {
        match self {
            PerformancePreset::Eco => 6,
            PerformancePreset::Balanced => 4,
            PerformancePreset::MaxPrivacy => 2,
        }
    }

    /// Downscaled input dimensions `(width, height)` for Thread 2 ONNX inference.
    pub fn inference_size(self) -> (u32, u32) {
        match self {
            PerformancePreset::Eco => (320, 180),
            PerformancePreset::Balanced => (384, 216),
            PerformancePreset::MaxPrivacy => (480, 270),
        }
    }
}

/// Hardware accelerator preference for background ML inference (Thread 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDevice {
    #[default]
    Cpu,
    Gpu,
}

impl ComputeDevice {
    pub const ALL: [ComputeDevice; 2] = [ComputeDevice::Cpu, ComputeDevice::Gpu];

    pub fn label(self) -> &'static str {
        match self {
            ComputeDevice::Cpu => "CPU",
            ComputeDevice::Gpu => "GPU (DirectML)",
        }
    }
}

/// Physical capture source configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    /// `"auto"` or `"index:<N>"`.
    pub source: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            source: "auto".to_owned(),
            width: 1280,
            height: 720,
            fps: 30,
        }
    }
}

/// Virtual camera output sink configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    pub linux_device: String,
    pub enabled: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            linux_device: "/dev/video10".to_owned(),
            enabled: true,
        }
    }
}

/// Per-module toggle and intensity setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModuleSetting {
    pub enabled: bool,
    pub intensity: Intensity,
}

impl Default for ModuleSetting {
    fn default() -> Self {
        Self {
            enabled: true,
            intensity: Intensity::Medium,
        }
    }
}

/// Settings for all six independent privacy defense modules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DefenseConfig {
    pub reflection: ModuleSetting,
    pub eye_gaze: ModuleSetting,
    pub hands_keyboard: ModuleSetting,
    pub text_pen: ModuleSetting,
    pub lip_reading: ModuleSetting,
    pub screens: ModuleSetting,
}

impl Default for DefenseConfig {
    fn default() -> Self {
        Self {
            reflection: ModuleSetting::default(),
            eye_gaze: ModuleSetting::default(),
            hands_keyboard: ModuleSetting::default(),
            text_pen: ModuleSetting::default(),
            lip_reading: ModuleSetting {
                enabled: false,
                intensity: Intensity::Medium,
            },
            screens: ModuleSetting::default(),
        }
    }
}

impl DefenseConfig {
    pub fn get(&self, id: DefenseId) -> &ModuleSetting {
        match id {
            DefenseId::Reflection => &self.reflection,
            DefenseId::EyeGaze => &self.eye_gaze,
            DefenseId::HandsKeyboard => &self.hands_keyboard,
            DefenseId::TextPen => &self.text_pen,
            DefenseId::LipReading => &self.lip_reading,
            DefenseId::Screens => &self.screens,
        }
    }

    pub fn get_mut(&mut self, id: DefenseId) -> &mut ModuleSetting {
        match id {
            DefenseId::Reflection => &mut self.reflection,
            DefenseId::EyeGaze => &mut self.eye_gaze,
            DefenseId::HandsKeyboard => &mut self.hands_keyboard,
            DefenseId::TextPen => &mut self.text_pen,
            DefenseId::LipReading => &mut self.lip_reading,
            DefenseId::Screens => &mut self.screens,
        }
    }
}

/// UI preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct UiConfig {
    pub debug_overlay: bool,
}

/// Global hotkey settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyConfig {
    pub toggle_pause: String,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            toggle_pause: "Ctrl+Shift+P".to_owned(),
        }
    }
}

/// Persistent application configuration stored in `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppConfig {
    pub paused: bool,
    pub preset: PerformancePreset,
    pub compute_device: ComputeDevice,
    pub camera: CameraConfig,
    pub output: OutputConfig,
    pub defenses: DefenseConfig,
    pub ui: UiConfig,
    pub hotkey: HotkeyConfig,
}

impl AppConfig {
    /// Load configuration from `path`, returning `AppConfig::default()` if the file does not exist.
    pub fn load_or_default(path: &Path) -> Result<Self, CoreError> {
        match fs::read_to_string(path) {
            Ok(raw) => {
                let mut cfg: Self = toml::from_str(&raw)?;
                if cfg.camera.source == "test_pattern" {
                    cfg.camera.source = "auto".to_owned();
                }
                Ok(cfg)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(CoreError::Io(err)),
        }
    }

    /// Atomically persist configuration to `path` via a sibling temporary file.
    pub fn save(&self, path: &Path) -> Result<(), CoreError> {
        let serialized = toml::to_string_pretty(self)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config.toml");
        let tmp_path = path.with_file_name(format!("{file_name}.tmp"));
        fs::write(&tmp_path, serialized)?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_config_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "camguard_test_{tag}_{}_{}.toml",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn missing_file_returns_default() {
        let path = temp_config_path("missing");
        let cfg = AppConfig::load_or_default(&path).unwrap();
        assert_eq!(cfg, AppConfig::default());
        assert!(!cfg.paused);
        assert_eq!(cfg.preset, PerformancePreset::Balanced);
        assert_eq!(cfg.compute_device, ComputeDevice::Cpu);
        assert!(!cfg.defenses.lip_reading.enabled);
        assert!(cfg.defenses.reflection.enabled);
    }

    #[test]
    fn round_trip_save_and_load() {
        let path = temp_config_path("roundtrip");
        let mut cfg = AppConfig::default();
        cfg.paused = true;
        cfg.preset = PerformancePreset::Eco;
        cfg.compute_device = ComputeDevice::Gpu;
        cfg.camera.source = "index:1".to_owned();
        cfg.defenses.lip_reading.enabled = true;
        cfg.defenses.hands_keyboard.intensity = Intensity::High;
        cfg.ui.debug_overlay = true;

        cfg.save(&path).unwrap();
        let loaded = AppConfig::load_or_default(&path).unwrap();
        assert_eq!(loaded, cfg);

        // Overwrite again to exercise atomic rename over existing target on Windows.
        cfg.paused = false;
        cfg.save(&path).unwrap();
        let loaded2 = AppConfig::load_or_default(&path).unwrap();
        assert!(!loaded2.paused);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn partial_toml_uses_defaults_for_missing_fields() {
        let path = temp_config_path("partial");
        fs::write(&path, "paused = true\npreset = \"max_privacy\"\n").unwrap();
        let loaded = AppConfig::load_or_default(&path).unwrap();
        assert!(loaded.paused);
        assert_eq!(loaded.preset, PerformancePreset::MaxPrivacy);
        assert_eq!(loaded.compute_device, ComputeDevice::Cpu);
        assert_eq!(loaded.camera.width, 1280);
        assert_eq!(loaded.camera.height, 720);
        assert_eq!(loaded.hotkey.toggle_pause, "Ctrl+Shift+P");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn legacy_config_ignores_start_minimized_and_normalizes_test_pattern() {
        let path = temp_config_path("legacy");
        fs::write(
            &path,
            "[camera]\nsource = \"test_pattern\"\n\n[ui]\nstart_minimized = true\ndebug_overlay = true\n",
        )
        .unwrap();
        let loaded = AppConfig::load_or_default(&path).unwrap();
        assert_eq!(loaded.camera.source, "auto");
        assert!(loaded.ui.debug_overlay);
        let _ = fs::remove_file(&path);
    }
}
