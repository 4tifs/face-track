use crate::model::{EncodeFailure, Quality, VideoMeta};
use crate::tracking::CropGeometry;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn configure_command(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

/// Checks whether FFmpeg and ffprobe are reachable on PATH.
pub fn check_ffmpeg_available() -> Result<String, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|e| format!("FFmpeg not found on PATH: {e}"))?;
    if !output.status.success() {
        return Err("FFmpeg exited with non-zero status on -version check".to_string());
    }
    let first_line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .unwrap_or("ffmpeg")
        .to_string();
    Ok(first_line)
}

/// Probes video metadata using `ffprobe`.
pub fn probe_video(path: &Path) -> Result<VideoMeta, String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ])
    .arg(path)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    configure_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run ffprobe (is FFmpeg installed on PATH?): {e}"))?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffprobe failed: {}", tail_lines(&err, 12)));
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Failed to parse ffprobe JSON: {e}"))?;

    let streams = json
        .get("streams")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "No streams found in media file".to_string())?;

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"))
        .ok_or_else(|| "No video stream found in file".to_string())?;

    let width = video_stream
        .get("width")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "Video stream missing width".to_string())? as u32;
    let height = video_stream
        .get("height")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "Video stream missing height".to_string())? as u32;

    let fps_str = video_stream
        .get("avg_frame_rate")
        .and_then(|v| v.as_str())
        .filter(|s| *s != "0/0")
        .or_else(|| video_stream.get("r_frame_rate").and_then(|v| v.as_str()))
        .unwrap_or("30/1");
    let (fps_num, fps_den) = parse_rational(fps_str);

    let duration_secs = video_stream
        .get("duration")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            json.get("format")
                .and_then(|f| f.get("duration"))
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        })
        .unwrap_or(0.0);

    let audio_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let has_audio = audio_stream.is_some();
    let audio_codec = audio_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    Ok(VideoMeta {
        width,
        height,
        fps_num,
        fps_den,
        duration_secs,
        has_audio,
        audio_codec,
    })
}

fn parse_rational(s: &str) -> (u32, u32) {
    if let Some((a, b)) = s.split_once('/') {
        let num = a.parse::<u32>().unwrap_or(30);
        let den = b.parse::<u32>().unwrap_or(1).max(1);
        if num == 0 {
            (30, 1)
        } else {
            (num, den)
        }
    } else if let Ok(v) = s.parse::<f64>() {
        if v.is_finite() && v > 0.0 {
            ((v * 1000.0).round() as u32, 1000)
        } else {
            (30, 1)
        }
    } else {
        (30, 1)
    }
}

/// Spawns an FFmpeg raw BGR24 frame decoder scaled to `decode_w x decode_h`.
pub struct RawFrameReader {
    child: Child,
    stdout: BufReader<std::process::ChildStdout>,
    frame_bytes: usize,
    stderr_buf: Arc<std::sync::Mutex<String>>,
    pub command_line: String,
}

impl RawFrameReader {
    pub fn spawn(
        input_path: &Path,
        decode_w: u32,
        decode_h: u32,
        max_frames: Option<u64>,
    ) -> Result<Self, String> {
        let mut cmd = Command::new("ffmpeg");
        // NOTE: "-vsync" was removed in FFmpeg 9 ("Unrecognized option
        // 'vsync'"), which made the decoder exit instantly with zero
        // frames. "-fps_mode passthrough" is its replacement.
        // "-map 0:v:0 -an" keeps audio out of the rawvideo pipe.
        cmd.args(["-v", "error", "-nostdin", "-i"])
            .arg(input_path)
            .args([
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                &format!("scale={decode_w}:{decode_h}:flags=area"),
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "-fps_mode",
                "passthrough",
            ]);
        if let Some(n) = max_frames {
            cmd.args(["-frames:v", &n.to_string()]);
        }
        cmd.arg("-")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_command(&mut cmd);

        let command_line = format!(
            "ffmpeg -v error -nostdin -i {:?} -map 0:v:0 -an -vf scale={decode_w}:{decode_h}:flags=area -pix_fmt bgr24 -f rawvideo -fps_mode passthrough -",
            input_path
        );
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn FFmpeg decoder: {e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to capture FFmpeg decoder stdout".to_string())?;
        // Drain stderr on a thread: an undrained pipe can deadlock
        // FFmpeg, and the text is needed for real error reporting.
        let stderr_buf = Arc::new(std::sync::Mutex::new(String::new()));
        if let Some(mut stderr) = child.stderr.take() {
            let buf = Arc::clone(&stderr_buf);
            std::thread::spawn(move || {
                let mut text = String::new();
                let _ = stderr.read_to_string(&mut text);
                if let Ok(mut guard) = buf.lock() {
                    *guard = text;
                }
            });
        }

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(decode_w as usize * decode_h as usize * 3, stdout),
            frame_bytes: decode_w as usize * decode_h as usize * 3,
            stderr_buf,
            command_line,
        })
    }

    /// Reads the next full BGR24 frame into `buf`. Returns `Ok(false)` on clean EOF.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool, String> {
        if buf.len() < self.frame_bytes {
            return Err("Frame buffer smaller than expected raw BGR24 frame".to_string());
        }
        let target = &mut buf[..self.frame_bytes];
        let mut read_total = 0usize;
        while read_total < self.frame_bytes {
            match self.stdout.read(&mut target[read_total..]) {
                Ok(0) => {
                    if read_total == 0 {
                        return Ok(false);
                    }
                    return Ok(false);
                }
                Ok(n) => read_total += n,
                Err(e) => return Err(format!("Error reading raw frame from FFmpeg: {e}")),
            }
        }
        Ok(true)
    }

    pub fn kill_and_wait(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Waits for the decoder to exit and returns (exit_code, stderr).
    pub fn finish(&mut self) -> (Option<i32>, String) {
        let status = self.child.wait().ok();
        // Give the stderr drain thread a moment to flush.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let stderr = self
            .stderr_buf
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        (status.and_then(|s| s.code()), stderr)
    }
}

impl Drop for RawFrameReader {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

/// Generates an FFmpeg `sendcmd` script updating `crop@ft` `(x, y)` per frame.
/// Only emits lines when coordinates change, keeping script files tiny even for long clips.
pub fn build_sendcmd_script(crop_path: &[(u32, u32)], fps: f64) -> String {
    let mut out = String::with_capacity(crop_path.len() * 24);
    let safe_fps = fps.max(1.0);
    let mut prev: Option<(u32, u32)> = None;

    for (idx, &(x, y)) in crop_path.iter().enumerate() {
        if prev == Some((x, y)) {
            continue;
        }
        // Slight -0.0005s nudge on frames > 0 ensures the command fires strictly before frame display.
        let t = if idx == 0 {
            0.0
        } else {
            ((idx as f64 / safe_fps) - 0.0005).max(0.0)
        };
        if let Some((px, py)) = prev {
            if px != x && py != y {
                out.push_str(&format!("{t:.6} [enter] crop@ft x {x}, crop@ft y {y};\n"));
            } else if px != x {
                out.push_str(&format!("{t:.6} [enter] crop@ft x {x};\n"));
            } else {
                out.push_str(&format!("{t:.6} [enter] crop@ft y {y};\n"));
            }
        } else {
            out.push_str(&format!("{t:.6} [enter] crop@ft x {x}, crop@ft y {y};\n"));
        }
        prev = Some((x, y));
    }

    out
}

/// Builds the FFmpeg video filter graph string for a dynamic crop (or fit-and-pad if source is narrower).
pub fn build_video_filter(
    geom: &CropGeometry,
    x0: u32,
    y0: u32,
    sendcmd_filename: &str,
) -> String {
    let crop_stage = format!(
        "sendcmd=f={sendcmd_filename},crop@ft=w={}:h={}:x={x0}:y={y0}:exact=1",
        geom.crop_w, geom.crop_h
    );

    if geom.fit_and_pad {
        format!(
            "{crop_stage},scale={}:{}:force_original_aspect_ratio=decrease:flags=lanczos,pad={}:{}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,format=yuv420p",
            geom.out_w, geom.out_h, geom.out_w, geom.out_h
        )
    } else {
        format!(
            "{crop_stage},scale={}:{}:flags=lanczos,setsar=1,format=yuv420p",
            geom.out_w, geom.out_h
        )
    }
}

/// Builds the exact NVENC-only FFmpeg argument list (no CPU fallback).
pub fn build_nvenc_args(
    input_path: &Path,
    output_path: &Path,
    filter_graph: &str,
    meta: &VideoMeta,
    quality: Quality,
    keep_audio: bool,
) -> Vec<String> {
    let cq = quality.cq_value().to_string();
    let mut args = vec![
        "-y".to_string(),
        "-nostdin".to_string(),
        "-hide_banner".to_string(),
        "-i".to_string(),
        input_path.to_string_lossy().to_string(),
        "-vf".to_string(),
        filter_graph.to_string(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-c:v".to_string(),
        "h264_nvenc".to_string(),
        "-preset".to_string(),
        "p6".to_string(),
        "-rc".to_string(),
        "vbr".to_string(),
        "-cq".to_string(),
        cq,
        "-b:v".to_string(),
        "0".to_string(),
        "-rc-lookahead".to_string(),
        "20".to_string(),
        "-spatial-aq".to_string(),
        "1".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
    ];

    if keep_audio && meta.has_audio {
        args.push("-map".to_string());
        args.push("0:a:0?".to_string());
        if is_mp4_safe_audio_codec(meta.audio_codec.as_deref()) {
            args.push("-c:a".to_string());
            args.push("copy".to_string());
        } else {
            args.push("-c:a".to_string());
            args.push("aac".to_string());
            args.push("-b:a".to_string());
            args.push("192k".to_string());
        }
    } else {
        args.push("-an".to_string());
    }

    args.push("-movflags".to_string());
    args.push("+faststart".to_string());
    args.push("-progress".to_string());
    args.push("pipe:1".to_string());
    args.push("-nostats".to_string());
    args.push(output_path.to_string_lossy().to_string());
    args
}

fn is_mp4_safe_audio_codec(codec: Option<&str>) -> bool {
    matches!(
        codec,
        Some("aac" | "mp3" | "ac3" | "eac3" | "alac")
    )
}

/// Runs the NVENC render. Never falls back to CPU encoding.
/// Deletes partial output on failure or cancellation.
#[allow(clippy::too_many_arguments)]
pub fn render_with_nvenc(
    item_id: u64,
    file_name: &str,
    input_path: &Path,
    output_path: &Path,
    meta: &VideoMeta,
    geom: &CropGeometry,
    crop_path: &[(u32, u32)],
    quality: Quality,
    keep_audio: bool,
    cancel_flag: &Arc<AtomicBool>,
    mut on_progress: impl FnMut(f32, &str),
) -> Result<(), EncodeFailure> {
    if crop_path.is_empty() {
        return Err(EncodeFailure {
            item_id,
            file_name: file_name.to_string(),
            cause: "No tracked frames were produced during analysis.".to_string(),
            exit_code: None,
            stderr_tail: String::new(),
            command_line: String::new(),
        });
    }

    // Put the sendcmd script in a unique temp directory and run ffmpeg with current_dir there
    // so Windows drive-letter colons never need fragile FFmpeg filter-string escaping.
    let job_dir = make_temp_job_dir(item_id);
    if let Err(e) = std::fs::create_dir_all(&job_dir) {
        return Err(EncodeFailure {
            item_id,
            file_name: file_name.to_string(),
            cause: format!("Failed to create temporary job directory: {e}"),
            exit_code: None,
            stderr_tail: String::new(),
            command_line: String::new(),
        });
    }

    let script_name = "track.cmd";
    let script_path = job_dir.join(script_name);
    let script_content = build_sendcmd_script(crop_path, meta.fps());
    if let Err(e) = std::fs::write(&script_path, script_content) {
        let _ = std::fs::remove_dir_all(&job_dir);
        return Err(EncodeFailure {
            item_id,
            file_name: file_name.to_string(),
            cause: format!("Failed to write FFmpeg crop command script: {e}"),
            exit_code: None,
            stderr_tail: String::new(),
            command_line: String::new(),
        });
    }

    // Ensure output directory exists.
    if let Some(parent) = output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let abs_input = std::path::absolute(input_path).unwrap_or_else(|_| input_path.to_path_buf());
    let abs_output = std::path::absolute(output_path).unwrap_or_else(|_| output_path.to_path_buf());

    let (x0, y0) = crop_path[0];
    let filter_graph = build_video_filter(geom, x0, y0, script_name);
    let args = build_nvenc_args(&abs_input, &abs_output, &filter_graph, meta, quality, keep_audio);
    let command_line = format!("ffmpeg {}", args.join(" "));

    let mut cmd = Command::new("ffmpeg");
    cmd.current_dir(&job_dir)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_command(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&job_dir);
            return Err(EncodeFailure {
                item_id,
                file_name: file_name.to_string(),
                cause: format!("Failed to launch FFmpeg (is ffmpeg.exe on PATH?): {e}"),
                exit_code: None,
                stderr_tail: e.to_string(),
                command_line,
            });
        }
    };

    // Drain stderr on a separate thread so FFmpeg never blocks on a full stderr pipe.
    let stderr_pipe = child.stderr.take();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut s) = stderr_pipe {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    });

    let total_frames = (crop_path.len() as f32).max(meta.total_frames_est() as f32).max(1.0);
    let mut canceled = false;

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            if cancel_flag.load(Ordering::Relaxed) {
                canceled = true;
                let _ = child.kill();
                break;
            }
            if let Ok(text) = line {
                if let Some(val) = text.strip_prefix("frame=") {
                    if let Ok(frame_num) = val.trim().parse::<f32>() {
                        let frac = (frame_num / total_frames).clamp(0.0, 0.99);
                        on_progress(frac, &format!("Rendering NVENC frame {} / {}", frame_num as u64, total_frames as u64));
                    }
                }
            }
        }
    }

    let status = child.wait();
    let stderr_full = stderr_handle.join().unwrap_or_default();
    let _ = std::fs::remove_dir_all(&job_dir);

    if canceled || cancel_flag.load(Ordering::Relaxed) {
        cleanup_partial_output(output_path);
        return Err(EncodeFailure {
            item_id,
            file_name: file_name.to_string(),
            cause: "Canceled by user.".to_string(),
            exit_code: None,
            stderr_tail: String::new(),
            command_line,
        });
    }

    let exit_code = status.as_ref().ok().and_then(|s| s.code());
    let ok = status.map(|s| s.success()).unwrap_or(false);

    if !ok {
        cleanup_partial_output(output_path);
        let tail = tail_lines(&stderr_full, 24);
        let cause = classify_ffmpeg_error(&stderr_full, exit_code);
        return Err(EncodeFailure {
            item_id,
            file_name: file_name.to_string(),
            cause,
            exit_code,
            stderr_tail: tail,
            command_line,
        });
    }

    on_progress(1.0, "Done");
    Ok(())
}

pub fn cleanup_partial_output(path: &Path) {
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
}

fn make_temp_job_dir(item_id: u64) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    std::env::temp_dir().join(format!("face-track-job-{item_id}-{stamp}"))
}

pub fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

/// Maps common FFmpeg / NVENC error signatures to plain-language diagnostics.
pub fn classify_ffmpeg_error(stderr: &str, exit_code: Option<i32>) -> String {
    let lower = stderr.to_lowercase();
    if lower.contains("incompatible client key")
        || lower.contains("does not support the required nvenc")
        || lower.contains("minimum required nvidia driver")
    {
        "NVIDIA driver does not support the NVENC API version required by FFmpeg. Update your NVIDIA driver or FFmpeg build.".to_string()
    } else if lower.contains("openencodesessionex failed")
        || lower.contains("out of memory")
        || lower.contains("incompatible device")
        || lower.contains("resource temporarily unavailable")
        || lower.contains("maximum number of concurrent sessions")
    {
        "NVENC encoder is busy or out of VRAM/sessions. Close other apps using GPU encoding (OBS, ShadowPlay, Premiere, etc.) and retry.".to_string()
    } else if lower.contains("no nvenc capable devices")
        || lower.contains("cannot load nvcuda")
        || lower.contains("cannot load libnvidia-encode")
        || lower.contains("unknown encoder 'h264_nvenc'")
    {
        "h264_nvenc is unavailable on this machine/FFmpeg build. Face Track requires NVENC (CPU fallback is disabled).".to_string()
    } else if lower.contains("permission denied") || lower.contains("read-only file system") {
        "Cannot write output file (permission denied or read-only folder).".to_string()
    } else if lower.contains("no space left") || lower.contains("disk full") {
        "Not enough free disk space to write the output video.".to_string()
    } else if lower.contains("invalid argument") && lower.contains("nvenc") {
        "NVENC rejected the requested output settings (check output resolution is even and supported by H.264 NVENC).".to_string()
    } else if let Some(code) = exit_code {
        format!("FFmpeg NVENC encoding failed with exit code {code}. See the last error lines below.")
    } else {
        "FFmpeg NVENC encoding failed. See the last error lines below.".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{RectU32, TrackingMode};

    #[test]
    fn sendcmd_script_skips_unchanged_frames() {
        let path = vec![(100, 0), (100, 0), (104, 0), (104, 2)];
        let script = build_sendcmd_script(&path, 30.0);
        let lines: Vec<&str> = script.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("crop@ft x 100, crop@ft y 0"));
        assert!(lines[1].contains("crop@ft x 104;"));
        assert!(lines[2].contains("crop@ft y 2;"));
    }

    #[test]
    fn nvenc_args_never_use_cpu_encoder() {
        let active = RectU32 { x: 0, y: 0, w: 1920, h: 1080 };
        let geom = CropGeometry::compute(active, 1080, 1920, TrackingMode::XOnly, 1.0);
        let filter = build_video_filter(&geom, 100, 0, "track.cmd");
        let meta = VideoMeta {
            width: 1920,
            height: 1080,
            fps_num: 24000,
            fps_den: 1001,
            duration_secs: 10.0,
            has_audio: true,
            audio_codec: Some("aac".to_string()),
        };
        let args = build_nvenc_args(
            Path::new("in.mp4"),
            Path::new("out.mp4"),
            &filter,
            &meta,
            Quality::High,
            true,
        );
        let joined = args.join(" ");
        assert!(joined.contains("-c:v h264_nvenc"));
        assert!(joined.contains("-preset p6"));
        assert!(joined.contains("-cq 18"));
        assert!(joined.contains("-rc-lookahead 20"));
        assert!(joined.contains("-spatial-aq 1"));
        assert!(joined.contains("-c:a copy"));
        assert!(!joined.contains("libx264"));
        assert!(!joined.contains("libx265"));
    }

    #[test]
    fn error_classifier_detects_nvenc_busy() {
        let msg = classify_ffmpeg_error("OpenEncodeSessionEx failed: out of memory (10)", Some(1));
        assert!(msg.to_lowercase().contains("busy") || msg.to_lowercase().contains("vram"));
    }
}
