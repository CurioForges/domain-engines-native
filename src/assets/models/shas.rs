//! SHAS: original XLS-R + classifier graph and the MIT-licensed non-strict pDAC.
//! pDAC is ported from mt-upc/SHAS (Copyright 2022 Machine Translation @ UPC),
//! via the existing production algorithm. See native/shas/LICENSE.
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
use std::{fs, ops::Range};

const MODEL: &str = "shas/multilingual-xls-r-300m-f32";
const CAPABILITY: &str = "speech-segmentation";
const RATE: usize = 16000;
const FRAME_RATE: f64 = 49.95;
const WINDOW: usize = 20 * RATE;
const HOP: usize = 10 * RATE;
// The actual S02 pipeline's parameters, fixed in the model asset rather than
// passing model-specific tuning through the public inference request.
const MAX_DURATION: f64 = 26.0;
const MIN_DURATION: f64 = 0.2;
const THRESHOLD: f32 = 0.5;

pub struct Shas {
    description: Description,
    source: Source,
}
impl Shas {
    pub fn f32(source: Source) -> Self {
        Self { description:Description {
            model:MODEL.into(),revision:"shas-multilingual@3bbb8e8787e3772512c47002a5d03b2897c96d8cfd85198201c1b3f7322fe212/xls-r-300m@683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b".into(),weight_precision:"F32".into(),
            capabilities:vec![Capability {route:Route{business:Business::Inference,delivery:Delivery::Single},session:false,intent:None,
                conditions:Some(json!({"mime_type":"audio/wav","sample_rate_hz":RATE,"channels":[1],"sample_formats":["pcm_s16le","float32"],"frame_rate_hz":FRAME_RATE,"window_seconds":20,"hop_seconds":10,"max_duration_seconds":MAX_DURATION,"min_duration_seconds":MIN_DURATION,"not_strict":true})),
                special:Some(SpecialCapability {name:CAPABILITY.into(),input_schema:json!({"type":"object","required":["audio"],"additionalProperties":false,"properties":{"audio":c4_schema()}}),result_schema:json!({"type":"object","required":["segments"],"additionalProperties":false,"properties":{"segments":{"type":"array","items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number","minimum":0}}}}}),chunk_schema:None})
            }]
        },source }
    }
}
impl Adapter for Shas {
    fn description(&self) -> &Description {
        &self.description
    }
    fn backend(&self) -> &'static str {
        "iree"
    }
    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        devices
            .iter()
            .filter(|d| {
                d.driver == "local-task"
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
        Ok(Box::new(ShasContext { execution }))
    }
}
struct ShasContext {
    execution: Box<dyn Execution>,
}
impl Context for ShasContext {
    fn execute(
        &mut self,
        input: Value,
        _emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        self.segment(&input, stop).map_err(RunError::changed)
    }
}
fn duration(r: &Range<usize>) -> f64 {
    r.len() as f64 / FRAME_RATE
}
fn trim(probs: &[f32], r: Range<usize>) -> Range<usize> {
    let Some(a) = r.clone().find(|&i| probs[i] >= THRESHOLD) else {
        return r.start..r.start;
    };
    let b = r.rev().find(|&i| probs[i] >= THRESHOLD).unwrap() + 1;
    a..b
}
// Original production non-strict pDAC: preserve a long segment when no
// probability valley allows a valid split. No artificial boundaries.
fn pdac(probs: &[f32]) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    let root = trim(probs, 0..probs.len());
    if root.is_empty() {
        return out;
    }
    let mut pending = vec![root];
    while let Some(segment) = pending.pop() {
        if duration(&segment) >= MAX_DURATION {
            let mut indices: Vec<_> = segment.clone().collect();
            indices.sort_by(|&a, &b| probs[a].total_cmp(&probs[b]).then(a.cmp(&b)));
            let split = indices
                .into_iter()
                .take_while(|&i| probs[i] <= THRESHOLD)
                .find_map(|i| {
                    let a = trim(probs, segment.start..i);
                    let b = trim(probs, i + 1..segment.end);
                    (duration(&a) > MIN_DURATION && duration(&b) > MIN_DURATION).then_some((a, b))
                });
            if let Some((a, b)) = split {
                pending.push(b);
                pending.push(a);
                continue;
            }
        }
        if duration(&segment) >= MIN_DURATION {
            let time =
                |frame: usize| ((frame as f64 / FRAME_RATE) * 1000.0).round_ties_even() / 1000.0;
            out.push([time(segment.start), time(segment.end)]);
        }
    }
    out
}
fn frame_offset(samples: usize) -> usize {
    ((samples as f64 / RATE as f64) * FRAME_RATE).round_ties_even() as usize
}
impl ShasContext {
    fn segment(&mut self, input: &Value, stop: &StopToken) -> Result<Value> {
        let file = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let wav = fs::read(file).map_err(Error::InputUnreadable)?;
        let pcm = wave::read_pcm(
            &wav,
            Some(RATE as u32),
            true,
            &[1],
            "SHAS needs WAV audio",
            "SHAS requires 16kHz mono PCM16 or float32 WAV",
        )?;
        if pcm.samples.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("finite PCM samples"));
        }
        let n = pcm.samples.len();
        if n < RATE / 2 {
            return Ok(json!({"capability":CAPABILITY,"result":{"segments":[]}}));
        }
        let frames = frame_offset(n).max(1);
        let mut acc = vec![0.0f64; frames];
        let mut counts = vec![0u32; frames];
        for pos in (0..n).step_by(HOP) {
            check_stop(stop)?;
            let len = (n - pos).min(WINDOW);
            if len < 3 * RATE / 10 && pos > 0 {
                break;
            }
            let bytes = pcm.samples[pos..pos + len]
                .iter()
                .copied()
                .flat_map(f32::to_le_bytes)
                .collect();
            let out = self
                .execution
                .execute(
                    &iree::Call {
                        export: "module.main".into(),
                        inputs: vec![iree::Argument::HostBuffer(iree::HostBufferView {
                            shape: vec![1, len],
                            element_type: iree::FLOAT_32,
                            encoding_type: iree::DENSE_ROW_MAJOR,
                            bytes,
                        })],
                    },
                    Control::default(),
                )?
                .downcast::<Vec<iree::Value>>()
                .map_err(|_| Error::Unsupported("SHAS IREE result"))?;
            check_stop(stop)?;
            if out.len() != 1 {
                return Err(Error::Unsupported("SHAS expects one probability tensor"));
            }
            let Some(iree::Value::Buffer(buf)) = out.into_iter().next() else {
                return Err(Error::Unsupported("SHAS probability tensor"));
            };
            // Fixed XLS-R convolution receptive field 400 samples; hop 320.
            let actual = 1 + (len - 400) / 320;
            if buf.shape() != [1, actual] || buf.element_type() != iree::FLOAT_32 {
                return Err(Error::Unsupported("SHAS probability shape"));
            }
            let data = buf.read_bytes()?;
            if data.len() != actual * 4 {
                return Err(Error::Unsupported("SHAS probability length"));
            }
            let offset = frame_offset(pos);
            for (i, frame) in data
                .chunks_exact(4)
                .enumerate()
                .take(frames.saturating_sub(offset))
            {
                let p = f32::from_le_bytes(frame.try_into().unwrap());
                if !p.is_finite() {
                    return Err(Error::Unsupported("nonfinite SHAS probability"));
                }
                acc[offset + i] += f64::from(p);
                counts[offset + i] += 1;
            }
            if pos + WINDOW >= n {
                break;
            }
        }
        let probs: Vec<f32> = acc
            .into_iter()
            .zip(counts)
            .map(|(a, c)| (a / f64::from(c.max(1))) as f32)
            .collect();
        let segments = pdac(&probs);
        Ok(json!({"capability":CAPABILITY,"result":{"segments":segments}}))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonstrict_preserves_long_contiguous_speech_and_splits_valley() {
        let mut p = vec![1.0; 1500];
        assert_eq!(pdac(&p).len(), 1);
        p[749] = 0.0;
        let s = pdac(&p);
        assert_eq!(s.len(), 2);
        assert!(s[0][1] < s[1][0]);
        assert!(pdac(&[0.0; 32]).is_empty());
        assert!(pdac(&[1.0; 5]).is_empty());
        assert_eq!(frame_offset(320000), 999);
        assert_eq!(frame_offset(160000), 500);
    }
}
