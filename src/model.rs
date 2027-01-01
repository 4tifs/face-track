use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackingMode {
    XOnly,
    YOnly,
    XY,
}

impl TrackingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::XOnly => "X only",
            Self::YOnly => "Y only",
            Self::XY => "X + Y",
        }
    }

    pub fn allows_zoom(self) -> bool {
        !matches!(self, Self::XOnly)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quality {
    High,
    Balanced,
}

impl Quality {
    pub fn label(self) -> &'static str {
        match self {
            Self::High => "High (CQ 18)",
            Self::Balanced => "Balanced (CQ 23)",
        }
    }

    pub fn cq_value(self) -> u8 {
        match self {
            Self::High => 18,
            Self::Balanced => 23,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputPreset {
    Vertical9x16,
    YouTube16x9,
    Square1x1,
    Portrait4x5,
    Landscape5x4,
    Custom,
}

impl OutputPreset {
    pub const ALL: [OutputPreset; 6] = [
        Self::Vertical9x16,
        Self::YouTube16x9,
        Self::Square1x1,
        Self::Portrait4x5,
        Self::Landscape5x4,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Vertical9x16 => "9:16 (1080x1920)",
            Self::YouTube16x9 => "16:9 YouTube (1920x1080)",
            Self::Square1x1 => "1:1 Square (1080x1080)",
            Self::Portrait4x5 => "4:5 (1080x1350)",
            Self::Landscape5x4 => "5:4 (1350x1080)",
            Self::Custom => "Custom",
        }
    }

    pub fn dimensions(self) -> Option<(u32, u32)> {
        match self {
            Self::Vertical9x16 => Some((1080, 1920)),
            Self::YouTube16x9 => Some((1920, 1080)),
            Self::Square1x1 => Some((1080, 1080)),
            Self::Portrait4x5 => Some((1080, 1350)),
            Self::Landscape5x4 => Some((1350, 1080)),
            Self::Custom => None,
        }
    }

    pub fn filename_tag(self, width: u32, height: u32) -> String {
        match self {
            Self::Vertical9x16 => "9x16".to_string(),
            Self::YouTube16x9 => "16x9".to_string(),
            Self::Square1x1 => "1x1".to_string(),
            Self::Portrait4x5 => "4x5".to_string(),
            Self::Landscape5x4 => "5x4".to_string(),
            Self::Custom => format!("{width}x{height}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    pub tracking_mode: TrackingMode,
    /// Zoom percentage in 100.0..=200.0. Used only in YOnly and XY modes.
    pub zoom_percent: f32,
    /// Smoothing strength in 0.0..=1.0 (0 = responsive, 1 = very smooth).
    pub smoothing: f32,
    pub quality: Quality,
    pub keep_audio: bool,
    pub output_same_as_source: bool,
    pub custom_output_dir: Option<PathBuf>,
    pub output_preset: OutputPreset,
    pub custom_width: u32,
    pub custom_height: u32,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            tracking_mode: TrackingMode::XOnly,
            zoom_percent: 125.0,
            smoothing: 0.55,
            quality: Quality::High,
            keep_audio: true,
            output_same_as_source: true,
            custom_output_dir: None,
            output_preset: OutputPreset::Vertical9x16,
            custom_width: 1080,
            custom_height: 1920,
        }
    }
}

impl AppSettings {
    /// Returns final output dimensions enforced to even integers in [64, 7680].
    pub fn output_dimensions(&self) -> (u32, u32) {
        let (raw_w, raw_h) = self
            .output_preset
            .dimensions()
            .unwrap_or((self.custom_width, self.custom_height));
        (clamp_even(raw_w, 64, 7680), clamp_even(raw_h, 64, 7680))
    }

    pub fn effective_zoom(&self) -> f32 {
        if self.tracking_mode.allows_zoom() {
            (self.zoom_percent / 100.0).clamp(1.0, 2.0)
        } else {
            1.0
        }
    }

    pub fn output_path_for(&self, input_path: &Path) -> PathBuf {
        let (w, h) = self.output_dimensions();
        let tag = self.output_preset.filename_tag(w, h);
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let dir = if self.output_same_as_source {
            input_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        } else {
            self.custom_output_dir
                .clone()
                .or_else(|| input_path.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."))
        };
        dir.join(format!("{stem}_{tag}_face.mp4"))
    }
}

pub fn clamp_even(val: u32, min: u32, max: u32) -> u32 {
    let clamped = val.clamp(min, max);
    (clamped / 2) * 2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemStatus {
    Queued,
    Analyzing,
    Rendering,
    Done,
    Failed,
}

impl ItemStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "Queued",
            Self::Analyzing => "Analyzing",
            Self::Rendering => "Rendering",
            Self::Done => "Done",
            Self::Failed => "Failed",
        }
    }

    pub fn is_finished(self) -> bool {
        matches!(self, Self::Done | Self::Failed)
    }
}

#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration_secs: f64,
    pub has_audio: bool,
    pub audio_codec: Option<String>,
}

impl VideoMeta {
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 {
            30.0
        } else {
            (self.fps_num as f64 / self.fps_den as f64).max(1.0)
        }
    }

    pub fn total_frames_est(&self) -> u64 {
        ((self.duration_secs * self.fps()).round() as u64).max(1)
    }

    pub fn format_duration(&self) -> String {
        let total = self.duration_secs.round().max(0.0) as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let s = total % 60;
        if h > 0 {
            format!("{h:02}:{m:02}:{s:02}")
        } else {
            format!("{m:02}:{s:02}")
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueueItem {
    pub id: u64,
    pub input_path: PathBuf,
    pub display_name: String,
    pub meta: Option<VideoMeta>,
    pub output_path: PathBuf,
    pub status: ItemStatus,
    pub progress: f32,
    pub stage_text: String,
    pub error: Option<EncodeFailure>,
}

#[derive(Debug, Clone)]
pub struct EncodeFailure {
    pub item_id: u64,
    pub file_name: String,
    pub cause: String,
    pub exit_code: Option<i32>,
    pub stderr_tail: String,
    pub command_line: String,
}

impl EncodeFailure {
    pub fn format_clipboard_text(&self) -> String {
        let code = self
            .exit_code
            .map(|c| c.to_string())
            .unwrap_or_else(|| "N/A".to_string());
        format!(
            "Face Track Error\nFile: {}\nCause: {}\nExit Code: {}\nCommand: {}\n\nLast Error Lines:\n{}",
            self.file_name, self.cause, code, self.command_line, self.stderr_tail
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RectU32 {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RectF32 {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone)]
pub struct FaceDetection {
    pub bbox: RectF32,
    pub score: f32,
    /// Five YuNet landmarks in source-frame coordinates:
    /// [right_eye, left_eye, nose_tip, right_mouth, left_mouth]
    pub landmarks: [(f32, f32); 5],
}

impl FaceDetection {
    /// Track point = eye midpoint blended with nose tip (65% eyes, 35% nose).
    pub fn track_point(&self) -> (f32, f32) {
        let eye_mid_x = 0.5 * (self.landmarks[0].0 + self.landmarks[1].0);
        let eye_mid_y = 0.5 * (self.landmarks[0].1 + self.landmarks[1].1);
        let nose_x = self.landmarks[2].0;
        let nose_y = self.landmarks[2].1;
        (0.65 * eye_mid_x + 0.35 * nose_x, 0.65 * eye_mid_y + 0.35 * nose_y)
    }

    /// Estimated frontality in [0.0, 1.0] from nose horizontal symmetry relative to eyes.
    pub fn frontality(&self) -> f32 {
        let re_x = self.landmarks[0].0;
        let le_x = self.landmarks[1].0;
        let nose_x = self.landmarks[2].0;
        let eye_span = (le_x - re_x).abs().max(1.0);
        let eye_mid_x = 0.5 * (re_x + le_x);
        let offset = (nose_x - eye_mid_x).abs() / (0.5 * eye_span);
        (1.0 - offset.min(1.0)).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8 pixels for the preview image.
    pub rgba: Vec<u8>,
    pub source_width: u32,
    pub source_height: u32,
    pub active_rect: RectU32,
    pub face_box: Option<RectF32>,
    pub track_point: Option<(f32, f32)>,
    pub landmarks: Option<[(f32, f32); 5]>,
    pub crop_rect: RectF32,
    pub face_found: bool,
    pub shot_cut: bool,
    pub stage_text: String,
    pub frame_index: u64,
    pub total_frames: u64,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    ItemMeta {
        id: u64,
        meta: VideoMeta,
    },
    ItemStatus {
        id: u64,
        status: ItemStatus,
        progress: f32,
        stage_text: String,
        output_path: Option<PathBuf>,
    },
    Preview(PreviewFrame),
    ItemDone {
        id: u64,
        output_path: PathBuf,
    },
    ItemFailed(EncodeFailure),
    ItemCanceled {
        id: u64,
    },
    QueueIdle,
}

#[derive(Debug, Clone)]
pub struct QueueItemStart {
    pub id: u64,
    pub input_path: PathBuf,
    pub display_name: String,
    pub meta: Option<VideoMeta>,
    pub settings: AppSettings,
}
