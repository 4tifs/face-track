use crate::model::{FaceDetection, RectF32};
use std::io::Cursor;
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;

/// MIT-licensed YuNet face detection model from OpenCV Zoo (~228 KB), embedded in the executable.
pub const YUNET_ONNX_BYTES: &[u8] = include_bytes!("../models/face_detection_yunet_2023mar.onnx");

/// Default analysis input resolution (multiples of 32 for YuNet strides 8/16/32).
const DEFAULT_IN_W: usize = 640;
const DEFAULT_IN_H: usize = 384;

type RunnablePlan = std::sync::Arc<TypedRunnableModel>;

pub struct YuNetDetector {
    plan: RunnablePlan,
    input_w: usize,
    input_h: usize,
    output_names: Vec<String>,
    score_threshold: f32,
    nms_threshold: f32,
    input_buf: Vec<f32>,
}

impl YuNetDetector {
    pub fn load_embedded(score_threshold: f32, nms_threshold: f32) -> Result<Self, String> {
        let mut cursor = Cursor::new(YUNET_ONNX_BYTES);
        let mut model = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| format!("Failed to parse embedded YuNet ONNX model: {e}"))?;

        let raw_shape = model
            .input_fact(0)
            .map_err(|e| format!("Failed to inspect YuNet input fact: {e}"))?
            .shape
            .clone();

        // Check whether model has fixed or symbolic H/W dimensions.
        let dims: Vec<_> = raw_shape.dims().collect();
        let (input_h, input_w) = if dims.len() == 4 {
            let h = dims[2].concretize().and_then(|d| d.to_i64().ok()).filter(|&v| v > 0);
            let w = dims[3].concretize().and_then(|d| d.to_i64().ok()).filter(|&v| v > 0);
            (
                h.map(|v| v as usize).unwrap_or(DEFAULT_IN_H),
                w.map(|v| v as usize).unwrap_or(DEFAULT_IN_W),
            )
        } else {
            (DEFAULT_IN_H, DEFAULT_IN_W)
        };

        let mut resolved_names = Vec::with_capacity(model.outputs.len());
        for (idx, outlet) in model.outputs.iter().enumerate() {
            let name = model
                .outlet_label(*outlet)
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    let n = &model.node(outlet.node).name;
                    if n.is_empty() {
                        format!("out_{idx}")
                    } else {
                        n.clone()
                    }
                });
            resolved_names.push(name);
        }

        model = model
            .with_input_fact(0, f32::fact([1usize, 3, input_h, input_w]).into())
            .map_err(|e| format!("Failed to set YuNet input shape ({input_w}x{input_h}): {e}"))?;

        let plan = model
            .into_optimized()
            .map_err(|e| format!("Failed to optimize YuNet graph: {e}"))?
            .into_runnable()
            .map_err(|e| format!("Failed to compile runnable YuNet plan: {e}"))?;

        Ok(Self {
            plan,
            input_w,
            input_h,
            output_names: resolved_names,
            score_threshold,
            nms_threshold,
            input_buf: vec![0f32; 3 * input_h * input_w],
        })
    }

    pub fn input_size(&self) -> (usize, usize) {
        (self.input_w, self.input_h)
    }

    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Detects faces on a tightly packed BGR24 image (`src_w x src_h`).
    /// Returned bounding boxes and 5 landmarks are in `src_w x src_h` pixel coordinates.
    pub fn detect_bgr(&mut self, bgr: &[u8], src_w: u32, src_h: u32) -> Result<Vec<FaceDetection>, String> {
        let sw = src_w as usize;
        let sh = src_h as usize;
        if sw == 0 || sh == 0 || bgr.len() < sw * sh * 3 {
            return Err("Invalid BGR frame buffer dimensions".to_string());
        }

        // Aspect-preserving letterbox resize into input_w x input_h (BGR float32, 0..255).
        let scale = (self.input_w as f32 / sw as f32).min(self.input_h as f32 / sh as f32);
        let scaled_w = ((sw as f32 * scale).round() as usize).clamp(1, self.input_w);
        let scaled_h = ((sh as f32 * scale).round() as usize).clamp(1, self.input_h);
        let pad_x = (self.input_w - scaled_w) / 2;
        let pad_y = (self.input_h - scaled_h) / 2;

        self.input_buf.fill(0.0);
        let plane = self.input_h * self.input_w;

        for dy in 0..scaled_h {
            let sy = ((dy as f32 + 0.5) / scale - 0.5)
                .clamp(0.0, (sh - 1) as f32) as usize;
            let dst_row = (pad_y + dy) * self.input_w + pad_x;
            for dx in 0..scaled_w {
                let sx = ((dx as f32 + 0.5) / scale - 0.5)
                    .clamp(0.0, (sw - 1) as f32) as usize;
                let sidx = (sy * sw + sx) * 3;
                let didx = dst_row + dx;
                self.input_buf[didx] = bgr[sidx] as f32; // B
                self.input_buf[plane + didx] = bgr[sidx + 1] as f32; // G
                self.input_buf[2 * plane + didx] = bgr[sidx + 2] as f32; // R
            }
        }

        let input = tract_ndarray::Array4::from_shape_vec(
            (1, 3, self.input_h, self.input_w),
            self.input_buf.clone(),
        )
        .map_err(|e| format!("Failed to build input tensor: {e}"))?
        .into_tensor();

        let outputs = self
            .plan
            .run(tvec!(input.into()))
            .map_err(|e| format!("YuNet inference failed: {e}"))?;

        let raw = self.decode_outputs(&outputs, src_w as f32, src_h as f32, scale, pad_x as f32, pad_y as f32)?;
        Ok(nms(raw, self.nms_threshold))
    }

    fn find_output_by_name(&self, outputs: &[TValue], target: &str) -> Option<Vec<f32>> {
        let pos = self
            .output_names
            .iter()
            .position(|n| n == target || n.contains(target))?;
        let tensor = outputs.get(pos)?;
        let view = tensor.to_plain_array_view::<f32>().ok()?;
        Some(view.iter().copied().collect())
    }

    fn decode_outputs(
        &self,
        outputs: &[TValue],
        src_w: f32,
        src_h: f32,
        scale: f32,
        pad_x: f32,
        pad_y: f32,
    ) -> Result<Vec<FaceDetection>, String> {
        let mut candidates = Vec::new();
        let inv_scale = 1.0 / scale.max(1e-6);

        for stride in [8usize, 16, 32] {
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let (Some(cls), Some(obj), Some(bbox), Some(kps)) = (
                self.find_output_by_name(outputs, &cls_name),
                self.find_output_by_name(outputs, &obj_name),
                self.find_output_by_name(outputs, &bbox_name),
                self.find_output_by_name(outputs, &kps_name),
            ) else {
                return Err(format!(
                    "YuNet output tensors missing for stride {stride} (found: {:?})",
                    self.output_names
                ));
            };

            let cols = self.input_w / stride;
            let rows = self.input_h / stride;
            let n = cols * rows;
            if cls.len() < n || obj.len() < n || bbox.len() < n * 4 || kps.len() < n * 10 {
                return Err(format!(
                    "Unexpected YuNet tensor sizes at stride {stride}: cls={} obj={} bbox={} kps={} expected n={n}",
                    cls.len(),
                    obj.len(),
                    bbox.len(),
                    kps.len()
                ));
            }

            let sf = stride as f32;
            for i in 0..n {
                let cls_s = cls[i].clamp(0.0, 1.0);
                let obj_s = obj[i].clamp(0.0, 1.0);
                let score = (cls_s * obj_s).sqrt();
                if score < self.score_threshold {
                    continue;
                }

                let r = (i / cols) as f32;
                let c = (i % cols) as f32;

                let b_off = i * 4;
                let cx = (c + bbox[b_off]) * sf;
                let cy = (r + bbox[b_off + 1]) * sf;
                let bw = bbox[b_off + 2].clamp(-10.0, 10.0).exp() * sf;
                let bh = bbox[b_off + 3].clamp(-10.0, 10.0).exp() * sf;

                let x1 = ((cx - bw * 0.5 - pad_x) * inv_scale).clamp(0.0, src_w);
                let y1 = ((cy - bh * 0.5 - pad_y) * inv_scale).clamp(0.0, src_h);
                let x2 = ((cx + bw * 0.5 - pad_x) * inv_scale).clamp(0.0, src_w);
                let y2 = ((cy + bh * 0.5 - pad_y) * inv_scale).clamp(0.0, src_h);

                if x2 - x1 < 4.0 || y2 - y1 < 4.0 {
                    continue;
                }

                let k_off = i * 10;
                let mut landmarks = [(0.0f32, 0.0f32); 5];
                for k in 0..5 {
                    let lx = ((c + kps[k_off + 2 * k]) * sf - pad_x) * inv_scale;
                    let ly = ((r + kps[k_off + 2 * k + 1]) * sf - pad_y) * inv_scale;
                    landmarks[k] = (lx.clamp(0.0, src_w), ly.clamp(0.0, src_h));
                }

                candidates.push(FaceDetection {
                    bbox: RectF32 {
                        x: x1,
                        y: y1,
                        w: x2 - x1,
                        h: y2 - y1,
                    },
                    score,
                    landmarks,
                });
            }
        }

        Ok(candidates)
    }
}

fn nms(mut detections: Vec<FaceDetection>, iou_threshold: f32) -> Vec<FaceDetection> {
    detections.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<FaceDetection> = Vec::new();
    for det in detections {
        let overlaps = kept
            .iter()
            .any(|k| crate::tracking::rect_iou(det.bbox, k.bbox) > iou_threshold);
        if !overlaps {
            kept.push(det);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_yunet_loads_and_runs() {
        assert_eq!(YUNET_ONNX_BYTES.len(), 232_589);
        let mut detector = YuNetDetector::load_embedded(0.6, 0.3)
            .expect("embedded YuNet ONNX model should load cleanly with tract");
        println!(
            "YuNet input={:?} outputs={:?}",
            detector.input_size(),
            detector.output_names()
        );
        // Smoke test on a blank 320x180 frame (should return 0 faces without crashing).
        let blank = vec![128u8; 320 * 180 * 3];
        let faces = detector
            .detect_bgr(&blank, 320, 180)
            .expect("inference should succeed on blank frame");
        assert!(faces.is_empty(), "expected no faces on uniform frame");

        if let Ok(bgr) = std::fs::read("/tmp/yunet_test_640x360.bgr") {
            let dets = detector
                .detect_bgr(&bgr, 640, 360)
                .expect("inference should succeed on portrait frame");
            println!("Detected {} face(s) on 640x360 portrait:", dets.len());
            for d in &dets {
                println!(
                    "  score={:.3} bbox=({:.1},{:.1},{:.1}x{:.1}) tp={:?} frontality={:.2} lms={:?}",
                    d.score,
                    d.bbox.x,
                    d.bbox.y,
                    d.bbox.w,
                    d.bbox.h,
                    d.track_point(),
                    d.frontality(),
                    d.landmarks
                );
            }
            assert!(!dets.is_empty(), "YuNet must detect the face in the portrait!");
            let face = &dets[0];
            let (tx, ty) = face.track_point();
            assert!(tx > 350.0 && tx < 520.0, "expected face on right third, got tx={tx}");
            assert!(ty > 70.0 && ty < 220.0, "expected face in upper half, got ty={ty}");
            assert!(face.frontality() > 0.65, "expected frontal face, got {}", face.frontality());
        }
    }
}
