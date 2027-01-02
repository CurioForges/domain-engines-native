//! Pyannote segmentation-3.0 with the original overlapped-speech detection output.
use super::{c4_schema, wave};
use crate::{
    Backend, Control, Device, DeviceKind, DeviceUse, Execution, Load, Prepare, StopToken,
    assets::{
        Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
        Plan, Result, Route, RunError, Source, SpecialCapability, scheduler::check_stop,
    },
    iree,
};
use serde_json::{Value, json};
use std::fs;

const MODEL: &str = "pyannote/segmentation-3.0-f32";
const CAPABILITY: &str = "overlap-detection";
const RATE: usize = 16000;
const WINDOW: usize = 10 * RATE;
const HOP: usize = RATE;
const FRAMES: usize = 589;
const CLASSES: usize = 7;
const FRAME: f64 = 10.0 / FRAMES as f64;

pub struct Overlap {
    description: Description,
    source: Source,
}
impl Overlap {
    pub fn f32(source: Source) -> Self {
        Self{description:Description{
            model:MODEL.into(),
            revision:"pyannote/segmentation-3.0@e66f3d3b9eb0873085418a7b813d3b369bf160bb/da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298".into(),
            weight_precision:"F32".into(),
            capabilities:vec![Capability{
                route:Route{business:Business::Inference,delivery:Delivery::Single},
                session:false,intent:None,
                conditions:Some(json!({"mime_type":"audio/wav","sample_rate_hz":RATE,"channels":[1],"sample_formats":["pcm_s16le","float32"],"time_unit":"seconds","window_seconds":10,"hop_seconds":1})),
                special:Some(SpecialCapability{name:CAPABILITY.into(),
                    input_schema:json!({"type":"object","required":["audio"],"additionalProperties":false,"properties":{"audio":c4_schema()}}),
                    result_schema:json!({"type":"object","required":["overlaps","duration"],"additionalProperties":false,"properties":{
                        "overlaps":{"type":"array","items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number","minimum":0}}},
                        "duration":{"type":"number","minimum":0}
                    }}),chunk_schema:None,
                }),
            }],
        },source}
    }
}
impl Adapter for Overlap {
    fn description(&self) -> &Description {
        &self.description
    }
    fn backend(&self) -> &'static str {
        "iree"
    }
    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        // The measured synchronous CPU HAL avoids per-frame asynchronous scheduling
        // and consumes no dedicated GPU resource; no invented CPU memory fact.
        devices
            .iter()
            .filter(|d| {
                d.driver == "local-sync"
                    && d.kind == DeviceKind::Cpu
                    && d.selection == DeviceUse::Execution
            })
            .map(|d| Plan {
                devices: vec![DeviceDemand::eager(d.id.clone(), 0)],
                split: None,
            })
            .collect()
    }
    fn open(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        _route: Route,
        stop: &StopToken,
    ) -> Result<Box<dyn Context>> {
        let loaded = backend.load(
            Load {
                artifact: self.source.native(),
                devices: &[],
                options: &(),
            },
            Control::default(),
        )?;
        check_stop(stop)?;
        let execution = loaded.prepare(Prepare {
            devices: std::slice::from_ref(&plan.devices[0].device),
            options: &iree::SessionOptions::default(),
        })?;
        Ok(Box::new(OverlapContext { execution }))
    }
}
struct OverlapContext {
    execution: Box<dyn Execution>,
}
impl Context for OverlapContext {
    fn execute(
        &mut self,
        input: Value,
        _emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        self.detect(&input, stop).map_err(RunError::changed)
    }
}
fn closest_frame(seconds: f64) -> usize {
    ((seconds - FRAME * 0.5) / FRAME).round_ties_even().max(0.0) as usize
}
fn chunks(n: usize) -> usize {
    if n <= WINDOW {
        1
    } else {
        1 + (n - WINDOW).div_ceil(HOP)
    }
}
fn hamming(frame: usize) -> f64 {
    0.54 - 0.46 * (2.0 * std::f64::consts::PI * frame as f64 / (FRAMES - 1) as f64).cos()
}
// The published segmentation model uses seven powerset classes. Standard
// pyannote conversion selects the highest scoring class; 4..=6 contain
// exactly two speakers. No diarization, separation or clustering is done.
fn overlap_frame(scores: &[u8]) -> Result<bool> {
    let mut best = (0, f32::NEG_INFINITY);
    for (i, b) in scores.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes(b.try_into().unwrap());
        if !v.is_finite() {
            return Err(Error::Unsupported("nonfinite pyannote score"));
        }
        if v > best.1 {
            best = (i, v);
        }
    }
    Ok(best.0 >= 4)
}
fn intervals(weights: &[f32], counts: &[f32]) -> Vec<[f64; 2]> {
    let mut intervals = Vec::new();
    let mut start = None;
    for (i, (weight, count)) in weights.iter().zip(counts).enumerate() {
        let score = if *count == 0.0 { 0.0 } else { weight / count };
        let t = (i as f64 + 0.5) * FRAME;
        match start {
            None if score > 0.5 => start = Some(t),
            Some(a) if score < 0.5 => {
                if t > a {
                    intervals.push([a, t]);
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(a) = start {
        let t = (weights.len() as f64 - 0.5) * FRAME;
        if t > a {
            intervals.push([a, t]);
        }
    }
    intervals
}
impl OverlapContext {
    fn detect(&mut self, input: &Value, stop: &StopToken) -> Result<Value> {
        let file = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let wav = fs::read(file).map_err(Error::InputUnreadable)?;
        let pcm = wave::read_pcm(
            &wav,
            Some(RATE as u32),
            true,
            &[1],
            "Pyannote needs WAV audio",
            "Pyannote requires 16kHz mono PCM16 or float32 WAV",
        )?;
        if pcm.samples.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("finite PCM samples"));
        }
        let n = pcm.samples.len();
        let count = chunks(n);
        let last = (count - 1) * HOP;
        // Original Pyannote Inference.aggregate uses the frame nearest the
        // end of the last chunk, plus one; loose crop removes padded tail.
        let frame_count = closest_frame((last + WINDOW) as f64 / RATE as f64) + 1;
        let final_count = if last + WINDOW > n {
            frame_count.min((n as f64 / RATE as f64 / FRAME).floor() as usize + 1)
        } else {
            frame_count
        };
        let mut weights = vec![0.0f32; frame_count];
        let mut counts = vec![0.0f32; frame_count];
        for i in 0..count {
            check_stop(stop)?;
            let begin = i * HOP;
            let len = (n - begin).min(WINDOW);
            let data = pcm.samples[begin..begin + len]
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, WINDOW - len))
                .flat_map(f32::to_le_bytes)
                .collect();
            let out = self
                .execution
                .execute(
                    &iree::Call {
                        export: "module.main_graph".into(),
                        inputs: vec![iree::Argument::HostBuffer(iree::HostBufferView {
                            shape: vec![1, 1, WINDOW],
                            element_type: iree::FLOAT_32,
                            encoding_type: iree::DENSE_ROW_MAJOR,
                            bytes: data,
                        })],
                    },
                    Control::default(),
                )?
                .downcast::<Vec<iree::Value>>()
                .map_err(|_| Error::Unsupported("Pyannote IREE result"))?;
            check_stop(stop)?;
            if out.len() != 1 {
                return Err(Error::Unsupported("Pyannote expects one output tensor"));
            }
            let Some(iree::Value::Buffer(buf)) = out.into_iter().next() else {
                return Err(Error::Unsupported("Pyannote output tensor"));
            };
            if buf.shape() != [1, FRAMES, CLASSES] || buf.element_type() != iree::FLOAT_32 {
                return Err(Error::Unsupported("Pyannote expected 589x7 FP32 scores"));
            }
            let bytes = buf.read_bytes()?;
            if bytes.len() != FRAMES * CLASSES * 4 {
                return Err(Error::Unsupported("Pyannote output length"));
            }
            let first = closest_frame(begin as f64 / RATE as f64);
            for (j, frame) in bytes.chunks_exact(CLASSES * 4).enumerate() {
                let w = hamming(j);
                counts[first + j] = (counts[first + j] as f64 + w) as f32;
                if overlap_frame(frame)? {
                    weights[first + j] = (weights[first + j] as f64 + w) as f32;
                }
            }
        }
        let overlaps = intervals(&weights[..final_count], &counts[..final_count]);
        Ok(
            json!({"capability":CAPABILITY,"result":{"overlaps":overlaps,"duration":n as f64/RATE as f64}}),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_original_window_count_and_threshold() {
        assert_eq!(chunks(48000), 1);
        assert_eq!(chunks(160000), 1);
        assert_eq!(chunks(160001), 2);
        assert_eq!(chunks(204800), 4);
        assert_eq!(closest_frame(0.0), 0);
        assert_eq!(closest_frame(1.0), 58);
        let result = intervals(&[0.0, 1.0, 0.5, 0.0], &[1.0; 4]);
        assert_eq!(result, vec![[1.5 * FRAME, 3.5 * FRAME]]);
    }
}
