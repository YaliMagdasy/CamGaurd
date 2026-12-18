# CamGuard

**CamGuard** is a lightweight, local-first **Anti-Side-Channel Privacy Virtual Camera** written in **Rust** for Windows and Linux. It sits between your physical webcam and video conferencing apps (Zoom, Google Meet, Microsoft Teams, Discord, OBS) to scrub unintentional visual leaks from your video feed in real time.

Video codecs like H.264, VP9, and AV1 strip away fragile adversarial pixel noise. CamGuard instead uses **compression-resilient countermeasures** (localized specular clamping/inpainting, spatial masking, and temporal decimation) applied only inside detected sensitive regions so your call stays sharp and natural.

---

## What Each Defense Does

| Defense | Side-Channel Threat | How It Works | Status |
|---|---|---|---|
| **Reflection Suppression** | **Screen & room reflections in eyeglasses and eyes.** Attackers or viewers can zoom into bright reflections on glasses lenses or corneas to read what is on your monitor. | Uses face/eye landmark boxes (`Glasses`, `LeftEye`, `RightEye`) to isolate the eye/lens zone, detects bright low-saturation specular glare, clamps highlight intensity, and inpaints from nearby non-glare pixels. *Note: Designed for eye/glasses reflections; use your meeting app's virtual background to hide wall mirrors or full room backgrounds.* | **Active** |
| **Eye & Gaze Anti-Inference** | **Gaze tracking & attention inference.** High-framerate iris and micro-saccade tracking can reveal what part of your screen you are reading or typing on. | Decimates and smooths updates inside detected eye ROIs so micro-saccades and exact gaze targets are obscured while keeping natural head motion. | Planned |
| **Hands & Keyboard Protection** | **Keystroke timing & hand inference.** Visible hands, wrists, or keyboard edges can leak typing cadence, passwords, and PINs. | Applies localized blur and temporal decimation around detected hands and keyboards to break fine finger-motion and keystroke-timing cues. | Planned |
| **Pen, Paper & Text Masking** | **Readable notes & handwriting.** Sticky notes, documents on your desk, or pen-tip movement can expose confidential text, even in brief frames. | Masks detected text blocks, paper sheets, and pen-tip motion before frames leave the virtual camera. | Planned |
| **Silent Lip-Reading Defense** | **Automated lip-reading (AVSR).** Even when muted, modern models can reconstruct spoken words from 30 FPS mouth video. | Leaves your mouth untouched when silent and applies brief, periodic feathered blur pulses inside detected `Mouth` ROIs while talking, disrupting silent lip-reading without twitching or artificial mouth artifacts. | **Active** |
| **Background Screens & Whiteboards** | **Secondary monitors, phones, & whiteboards.** Background displays or whiteboards behind you often leak code, messages, or diagrams. | Selectively blurs detected screens, laptops, phones, and whiteboards without blurring your face or foreground. | Planned |

---

## Controls & Performance Tuning

### Protection & Hotkey
- **Protection Active / Paused (`Ctrl+Shift+P`):** Instantly toggles CamGuard between filtering and raw hardware passthrough (useful when you intentionally want to show something to the camera).
- **Hide vs. Quit:** **Hide** (or clicking the window close `X`) minimizes CamGuard to the system tray while keeping the virtual camera running; **Quit** exits CamGuard completely.

### Mode (Background AI Scan Budget)
**Mode** controls how often and at what internal resolution the background AI detector scans your frames; it **never reduces your webcam or virtual camera output resolution** (e.g., your call stays `1280×720`):
- **Eco (Weak PC):** Scans `1/6` frames at `320×180` internal input. Lowest CPU usage.
- **Balanced:** Scans `1/4` frames at `320×320` internal input. Default balance of responsiveness and CPU.
- **Max Privacy:** Scans `1/2` frames at `480×270` internal input. Fastest tracking for quick head movement.

### Priority (`1` · `2` · `3`)
Each defense has an independent **Priority** selector (`1` = Green/Low, `2` = Yellow/Medium, `3` = Red/High). **More priority = more resources:** higher priority increases filter strength, blend radius, and sensitivity at a slightly higher CPU cost.

---

## 100% Local & Private

- **Zero cloud calls, zero telemetry.** Every frame stays strictly in memory on your machine.
- On first run with a face defense active, CamGuard automatically downloads and caches two open-source components locally in `models/`:
  - **YuNet (`face_detection_yunet_2023mar_int8.onnx`, ~98 KB, MIT License):** Lightweight face & 5-keypoint detector.
  - **Microsoft ONNX Runtime (`v1.22.0`, MIT License):** `onnxruntime.dll` (Windows) / `libonnxruntime.so` (Linux) loaded dynamically at runtime. *(Not downloaded again if already present in `models/` or beside the executable.)*

---

## Architecture

```text
+-------------------------------------------------------------------------------+
| Thread 1: Real-Time Loop (30 FPS, pre-allocated RGB24 buffers)                |
|  Physical Webcam (nokhwa)                                                     |
|       │                                                                       |
|       ▼                                                                       |
|  DefensePipeline (instant raw passthrough when paused)                        |
|       ├─► Windows: CamGuard DirectShow Filter ("CamGuard Virtual Camera")     |
|       │            (or OBS Virtual Camera fallback if installed)              |
|       ├─► Linux:   v4l2loopback (/dev/video10, YUYV)                          |
|       └─► PreviewSlot (try_lock, active only when Live Preview is expanded)   |
+-------------------------------------------------------------------------------+
        ▲ smoothed TrackedRoi snapshot (lock-free, EMA + brief hold-over)
+-------------------------------------------------------------------------------+
| Thread 2: Async ML Worker (camguard-ml)                                       |
|  Downscaled frame (stride 2/4/6 by Mode) ─► YuNet (ONNX Runtime) ─► ROIs      |
+-------------------------------------------------------------------------------+
        ▲ commands / telemetry
+-------------------------------------------------------------------------------+
| UI & OS Integration: egui control panel + system tray + global hotkey         |
+-------------------------------------------------------------------------------+
```

---

## Setup & Installation

### Windows (Standalone - No OBS Required)
1. Keep `camguard.exe` and `camguard_vcam.dll` in the same folder.
2. Launch `camguard.exe`, then click **Install Driver** in the **Devices** section (or run `camguard.exe --install-vcam`) and accept the one-time Windows UAC prompt.
3. Select **CamGuard Virtual Camera** inside Zoom, Google Meet, Microsoft Teams, Discord, or OBS.
4. To remove the virtual camera driver later, click **Uninstall Driver** or run `camguard.exe --uninstall-vcam`.

*(If OBS Studio is already installed, CamGuard can also use OBS Virtual Camera automatically as a fallback.)*

### Linux
1. Load `v4l2loopback`:
   ```bash
   sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="CamGuard" exclusive_caps=1
   ```
2. Install system build/runtime libraries (Debian/Ubuntu):
   ```bash
   sudo apt-get install libv4l-dev libgtk-3-dev libayatana-appindicator3-dev libxdo-dev libclang-dev
   ```

---

## Building from Source

Requires **Rust 1.92+** (and Visual Studio C++ Build Tools on Windows).

```bash
# Build camguard binary and camguard_vcam DirectShow DLL in release mode
cargo build --release

# Run the GUI control panel in dev mode
cargo run -p camguard-app

# Run the workspace test suite
cargo test --workspace
```

### CLI Options
```text
camguard [OPTIONS]
    --config <PATH>        Path to config.toml (default: config.toml)
    --headless-frames <N>  Capture and process N frames without GUI, print telemetry, and exit
    --install-vcam         Register standalone CamGuard Virtual Camera (Windows UAC)
    --uninstall-vcam       Unregister standalone CamGuard Virtual Camera (Windows UAC)
    -h, --help             Show help
```

### Configuration
CamGuard reads and automatically persists settings to `config.toml` in the working directory. See [config.example.toml](config.example.toml) for all available fields.

---

## License

Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`).

- Free for personal, academic, research, and other **noncommercial** use.
- **Commercial use is not permitted** without prior written permission / a commercial license from the author.

`Required Notice: Copyright (c) 2026 Yali`
