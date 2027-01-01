# Face Track

A lightweight, single-executable desktop video editor that automatically detects and tracks the main face in movie clips and renders a smoothly stabilized crop using FFmpeg + NVIDIA NVENC.

- **Pure Rust + Embedded YuNet (MIT)**: No Python, no pip, no venv, no external DLLs.
- **Commercial-safe model**: Uses OpenCV Zoo `face_detection_yunet_2023mar.onnx` (MIT license, 232,589 bytes, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`) embedded directly inside the executable via `include_bytes!`. No InsightFace/SCRFD weights are used.
- **NVENC only**: Renders with `h264_nvenc` (`preset p6`, `CQ 18` High / `CQ 23` Balanced, `rc-lookahead 20`, `spatial-aq 1`). No CPU fallback.
- **Generic x86-64**: No `target-cpu=native`. Uses only OS system libraries.

---

## Requirements on Windows 11

- **FFmpeg & ffprobe** installed and on `PATH` (must include `h264_nvenc` support).
- **NVIDIA GPU** with up-to-date drivers (tuned for RTX 3070 Laptop GPU).
- No Python or extra runtimes needed.

---

## Building Natively on Windows 11 (MSVC)

1. Install **Rust** (`rustup-init.exe`) with the default **`x86_64-pc-windows-msvc`** toolchain and **Visual Studio Build Tools** ("Desktop development with C++").
2. Double-click **`build-windows.bat`** (or run `.\build-windows.ps1` in PowerShell).
3. The script will:
   - Run all unit tests (including loading and running the embedded YuNet ONNX model).
   - Build the stripped release binary at `target\x86_64-pc-windows-msvc\release\face-track.exe`.
   - Print the **exact `.exe` size** in bytes and MB.
   - Run `dumpbin /dependents` (if available) so you can confirm only Windows system DLLs are linked.
   - Launch `face-track.exe` and confirm the process stays running without crashing.

Alternatively, push this folder to GitHub and run the **Build Windows (MSVC)** workflow (`.github/workflows/build-windows.yml`), which builds natively on `windows-latest` and uploads `face-track.exe` as a downloadable artifact.

---

## How to Use

1. **Add videos**: Drag & drop one or more clips anywhere onto the window, or click **`+ Add Videos`**.
2. **Choose settings** (right panel; changes made mid-queue apply to items not yet started):
   - **Tracking mode**:
     - **X only** *(default)*: Full active-picture height, slides left/right only. Zoom is disabled.
     - **Y only**: Horizontal position locked to center, slides up/down (uses zoom headroom).
     - **X + Y**: Follows both axes.
   - **Zoom (100%–200%, default 125%)**: Enabled only for **Y only** and **X + Y**.
   - **Smoothing (0%–100%)**: Controls the One Euro filter, deadzone, and max pan speed per enabled axis.
   - **Output size**:
     - Presets: `9:16 (1080x1920)` *(default)*, `16:9 YouTube (1920x1080)`, `1:1 Square (1080x1080)`, `4:5 (1080x1350)`, `5:4 (1350x1080)`.
     - **Custom**: Enter any width/height (clamped to even values between `64` and `7680`).
     - Filenames automatically reflect your choice: e.g. `clip_9x16_face.mp4`, `clip_1x1_face.mp4`, `clip_1080x1080_face.mp4`.
   - **Quality**: **High** (`CQ 18`) or **Balanced** (`CQ 23`).
   - **Keep audio**: On by default (stream-copied when MP4-compatible, otherwise AAC 192k).
   - **Output folder**: Same folder as each source video, or a custom folder.
3. **Run the queue**: Click **`Start Queue`**.
   - Items process one by one with **`Processing X of Y`** in the top bar.
   - During analysis, the live preview displays:
     - **Green box**: Detected main face
     - **Yellow dot**: Track point (65% eye midpoint + 35% nose tip)
     - **Blue rectangle**: Active crop window (outside area dimmed)
     - **Center line** & **FACE FOUND / FACE LOST** badge
     - **SHOT CUT** indicator when tracking resets on a hard cut
   - Use **`Cancel Current`**, **`Stop Queue`**, **`Remove`**, or **`Clear Finished`** at any time.
4. **If NVENC/FFmpeg fails**:
   - The item is marked **Failed**, any partial output file is deleted, and the queue pauses.
   - An error dialog displays the plain-language cause, FFmpeg exit code, and last stderr lines with **`Copy Error`** and **`Retry`** buttons.

---

## Tracking Details

- **Black-bar detection**: Samples early frames to detect letterbox/pillarbox bars and crops strictly inside the real picture (no black bars in output; if none exist, uses the full frame).
- **No stretching**: If the source active picture is narrower than the chosen output aspect ratio, Face Track fits inside and pads instead of stretching.
- **Main face continuity**: Prefers large, frontal, high-confidence faces with continuity bias toward the previous track position, resetting cleanly on shot cuts.
- **Lost-face handling**: Interpolates across short gaps within the same shot and holds at shot boundaries, then applies a **One Euro filter + deadzone + max pan speed** clamped strictly inside the active picture.
- **Dynamic cropping**: Uses FFmpeg `sendcmd` + `crop@ft` inside a temporary working directory (no Windows command-line length limit and no drive-letter escaping issues).

---

## Troubleshooting & Startup Log

Face Track logs every startup stage and panic message to **`face-track.log`**:

1. **Primary location**: Next to `face-track.exe` (e.g. `...\face-track.log`).
2. **Fallback location** (if the exe directory is read-only): `%TEMP%\face-track.log` (on Linux: `/tmp/face-track.log`).

If the window or graphics context fails to start (or panics), Face Track shows a **Windows error dialog** with the exact cause and the full path to `face-track.log`.

Renderer notes: Face Track uses `eframe`'s `Glow` (OpenGL) renderer with `multisampling = 0` for maximum compatibility and small binary size on hybrid Intel + NVIDIA laptops.

---

## License

- Face Track application source: MIT.
- Embedded YuNet ONNX model (`models/face_detection_yunet_2023mar.onnx`): MIT License — see `models/LICENSE.yunet`.
