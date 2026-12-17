# CamGuard

**CamGuard** is a lightweight, cross-platform (Windows & Linux), source-available desktop application written in **Rust** that acts as a real-time **Anti-Side-Channel Privacy Virtual Camera** between your physical webcam and video conferencing apps (Zoom, Google Meet, Microsoft Teams, OBS).

Unlike fragile adversarial pixel noise (which H.264/VP9/AV1 video compression strips away), CamGuard uses compression-resilient countermeasures: localized spatial masking/blur, specular glare clamping, and ROI temporal decimation.

## Roadmap Status
- [x] **Phase 1 — Project Scaffold & Passthrough:** Workspace crates, pre-allocated 720p30 capture/output loop (with synthetic test-pattern fallback), standalone Windows DirectShow Virtual Camera DLL (`camguard_vcam.dll` — no OBS Studio required) + OBS fallback & Linux `v4l2loopback` sink, `egui` control panel, system tray, global pause hotkey (`Ctrl+Shift+P`), and `config.toml` persistence.
- [ ] **Phase 2 — Inference Engine & Face Pipeline:** `ort` async worker, automated quantized ONNX model downloader, Reflection Suppression, Eye/Gaze Anti-Inference, and Silent Lip-Reading Defense.
- [ ] **Phase 3 — Hands, Pen, Text & Screens Pipeline:** Palm/hand landmarks, YOLOX-S object detection, PP-OCR text detection, and selective background screen/whiteboard masking.
- [ ] **Phase 4 — Optimization & Packaging:** Hot-loop SIMD/CPU tuning, memory profiling, and release packaging.

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
| Thread 1: Real-Time Loop (30 FPS, zero per-frame allocations)               |
|  Physical Webcam (nokhwa) / Test Pattern                                    |
|       │  RGB24 (PreallocatedFrame)                                          |
|       ▼                                                                     |
|  DefensePipeline (instant raw passthrough when paused)                      |
|       ├─► Windows: Standalone CamGuard DirectShow Filter ("CamGuardVirtualCamVideo")
|       │            (or OBS Virtual Camera fallback if already installed)    |
|       ├─► Linux:   v4l2loopback (/dev/video10, YUYV)                        |
|       └─► PreviewSlot (try_lock, active only when UI preview is expanded)   |
+-----------------------------------------------------------------------------+
        ▲ latest tracked ROIs (lock-free snapshot, Phases 2-3)
+-----------------------------------------------------------------------------+
| Thread 2: Async ML Worker (camguard-ml, Phases 2-3)                         |
|  Downscaled frames (stride 2..6 by preset) -> ONNX Runtime -> ROI Smoother  |
+-----------------------------------------------------------------------------+
        ▲ commands / telemetry
+-----------------------------------------------------------------------------+
| UI & OS Integration: eframe/egui popover + tray-icon + global-hotkey        |
+-----------------------------------------------------------------------------+
```

## Setup & Prerequisites

### Windows (Standalone — No OBS Required)
- **Built-in Virtual Camera Driver (`camguard_vcam.dll`):** CamGuard builds its own pure-Rust DirectShow filter DLL alongside `camguard.exe`.
  - Keep `camguard.exe` and `camguard_vcam.dll` in the same folder (or zip them together for GitHub Releases).
  - Click **Install Driver** in the **Devices** section of the CamGuard UI (or run `camguard.exe --install-vcam`), accept the one-time Windows UAC prompt, and **"CamGuard Virtual Camera"** will appear in Zoom, Google Meet, Microsoft Teams, Discord, and OBS.
  - To uninstall later, click **Uninstall Driver** or run `camguard.exe --uninstall-vcam`.
  - *(If you already have OBS Studio installed, CamGuard also supports OBS Virtual Camera as an automatic fallback without extra setup.)*
- **Rust Toolchain (for building from source):** Rust `1.92.0+` (`stable-x86_64-pc-windows-msvc`) + Visual Studio C++ Build Tools.

### Linux
- **Virtual Camera Driver (`v4l2loopback`):**
  ```bash
  sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="CamGuard" exclusive_caps=1
  ```
- **System Libraries (Debian/Ubuntu):**
  ```bash
  sudo apt-get install libv4l-dev libgtk-3-dev libayatana-appindicator3-dev libxdo-dev libclang-dev
  ```

## Building & Running

```bash
# Build both camguard.exe and camguard_vcam.dll in release mode
cargo build --release

# Build and run the GUI control panel
cargo run -p camguard-app

# Force the synthetic 720p color-bar source (useful without a physical webcam)
cargo run -p camguard-app -- --test-pattern

# Headless smoke test (15 frames, prints telemetry summary and exits)
cargo run -p camguard-app -- --test-pattern --headless-frames 15
```

See [config.example.toml](config.example.toml) for all configuration options.

## License
Licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`).

- Free for personal, academic, research, and other **noncommercial** use.
- **Commercial use is not permitted** without prior written permission / a commercial license from the author.

`Required Notice: Copyright (c) 2026 Yali`
