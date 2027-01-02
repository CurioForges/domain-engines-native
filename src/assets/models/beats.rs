//! BEATs iter3+ AS2M cpt2: original five AudioSet probabilities, no pipeline decisions.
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
use std::{
    fs,
    path::{Path, PathBuf},
    ptr,
};

#[allow(non_camel_case_types, non_snake_case, unsafe_op_in_unsafe_fn)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/beats-fbank.rs"));
}

const CAPABILITY: &str = "singing-detection";
const MODEL: &str = "beats/iter3-plus-as2m-cpt2-f32";
const LABELS: [(&str, usize); 5] = [
    ("speech", 20),
    ("singing", 49),
    ("choir", 290),
    ("rapping", 493),
    ("music", 2),
];
const MIN_SAMPLES: usize = 16000;
const MAX_SAMPLES: usize = 30 * MIN_SAMPLES;
const BINS: usize = 128;

pub struct Beats {
    description: Description,
    source: Source,
    fbank_lib: PathBuf,
}

impl Beats {
    pub fn f32(source: Source, fbank_lib: PathBuf) -> Self {
        let probability = json!({"type":"number","minimum":0,"maximum":1});
        let properties: serde_json::Map<_, _> = LABELS
            .iter()
            .map(|(name, _)| ((*name).to_owned(), probability.clone()))
            .collect();
        Self {
            description: Description {
                model: MODEL.into(),
                revision: "BEATs-iter3-plus-AS2M-cpt2@e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c".into(),
                weight_precision: "F32".into(),
                capabilities: vec![Capability {
                    route: Route { business: Business::Inference, delivery: Delivery::Single },
                    session: false,
                    intent: None,
                    conditions: Some(json!({"mime_type":"audio/wav","sample_rate_hz":16000,"channels":[1],"sample_formats":["pcm_s16le","float32"],"min_model_samples":MIN_SAMPLES,"max_model_samples":MAX_SAMPLES,"output":"raw probabilities"})),
                    special: Some(SpecialCapability {
                        name: CAPABILITY.into(),
                        input_schema: json!({"type":"object","required":["audio"],"additionalProperties":false,"properties":{"audio":c4_schema()}}),
                        result_schema: json!({"type":"object","required":LABELS.map(|(name,_)|name),"properties":properties,"additionalProperties":false}),
                        chunk_schema: None,
                    }),
                }],
            },
            source,
            fbank_lib,
        }
    }

    pub fn gpu_load_config(&self) -> Value {
        json!({"model":MODEL,"revision":self.description.revision,"precision":"F32","backend":"iree","runtime":"v3.11.0/e4a3b0405d7d23554da26403658d0e8c3c5ecf25","driver":"vulkan","export":"module.main","target":"ampere","max_samples":MAX_SAMPLES,"fbank":"kaldi-native-fbank-1.24.0"})
    }
}

impl Adapter for Beats {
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
                d.driver == "vulkan"
                    && d.kind == DeviceKind::Gpu
                    && d.selection == DeviceUse::Execution
            })
            .map(|d| Plan {
                devices: vec![DeviceDemand::confirm_gpu(d.id.clone())],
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
        let features = Fbank::open(&self.fbank_lib)?;
        let loaded = backend.load(
            Load {
                artifact: self.source.native(),
                devices: &[],
                options: &(),
            },
            Control::default(),
        )?;
        check_stop(stop)?;
        // Only the documented Vulkan device-memory shortage is a retryable admission failure.
        let execution = loaded
            .prepare(Prepare {
                devices: std::slice::from_ref(&plan.devices[0].device),
                options: &iree::SessionOptions::default(),
            })
            .map_err(|e| match &e {
                crate::Error::Native {
                    code: Some(8),
                    detail,
                    ..
                } if detail.contains("VK_ERROR_OUT_OF_DEVICE_MEMORY") => Error::ResourceUnavailable,
                _ => e.into(),
            })?;
        Ok(Box::new(BeatsContext {
            execution,
            features,
        }))
    }
}

struct Fbank {
    api: raw::Api,
}
struct NativeFeatures<'a> {
    value: raw::atelier_fbank_result,
    api: &'a raw::Api,
}
impl Drop for NativeFeatures<'_> {
    fn drop(&mut self) {
        unsafe { self.api.atelier_fbank_release(&mut self.value) }
    }
}
impl Fbank {
    fn open(path: &Path) -> Result<Self> {
        let api = unsafe { raw::Api::new(path) }.map_err(|error| {
            crate::Error::native("load native BEATs fbank", None, error.to_string())
        })?;
        Ok(Self { api })
    }
    fn features(&self, samples: &[f32]) -> Result<(usize, Vec<u8>)> {
        let mut result = NativeFeatures {
            value: raw::atelier_fbank_result {
                data: ptr::null_mut(),
                frames: 0,
                bins: 0,
            },
            api: &self.api,
        };
        let code = unsafe {
            self.api
                .atelier_fbank_extract(samples.as_ptr(), samples.len(), &mut result.value)
        };
        if code != 0 {
            return Err(crate::Error::native(
                "atelier_fbank_extract",
                i64::from(code),
                "native Kaldi fbank failed",
            )
            .into());
        }
        let f = &result.value;
        if f.data.is_null() || f.frames == 0 || f.frames > samples.len() || f.bins != BINS {
            return Err(Error::Unsupported("invalid native fbank shape"));
        }
        let values = unsafe { std::slice::from_raw_parts(f.data, f.frames * BINS) };
        // Official BEATs preprocessing normalizes the library's log fbank.
        let bytes = values
            .iter()
            .flat_map(|value| ((value - 15.41663f32) / (2.0 * 6.55582f32)).to_le_bytes())
            .collect();
        Ok((f.frames, bytes))
    }
}

fn model_samples(samples: &[f32]) -> Result<Vec<f32>> {
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput("BEATs nonempty finite waveform"));
    }
    let n = samples.len();
    if n > MAX_SAMPLES {
        let start = (n - MAX_SAMPLES) / 2;
        Ok(samples[start..start + MAX_SAMPLES]
            .iter()
            .map(|x| x * 32768.0)
            .collect())
    } else if n < MIN_SAMPLES {
        Ok(samples
            .iter()
            .cycle()
            .take(MIN_SAMPLES)
            .map(|x| x * 32768.0)
            .collect())
    } else {
        Ok(samples.iter().map(|x| x * 32768.0).collect())
    }
}

struct BeatsContext {
    execution: Box<dyn Execution>,
    features: Fbank,
}
impl Context for BeatsContext {
    fn execute(
        &mut self,
        input: Value,
        _emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        self.classify(&input, stop).map_err(RunError::changed)
    }
}
impl BeatsContext {
    fn classify(&mut self, input: &Value, stop: &StopToken) -> Result<Value> {
        let path = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let wav = fs::read(path).map_err(Error::InputUnreadable)?;
        let pcm = wave::read_pcm(
            &wav,
            Some(16000),
            true,
            &[1],
            "BEATs needs WAV audio",
            "BEATs requires 16kHz mono PCM16 or float32 WAV",
        )?;
        let samples = model_samples(&pcm.samples)?;
        check_stop(stop)?;
        let (frames, bytes) = self.features.features(&samples)?;
        check_stop(stop)?;
        let output = self
            .execution
            .execute(
                &iree::Call {
                    export: "module.main".into(),
                    inputs: vec![iree::Argument::HostBuffer(iree::HostBufferView {
                        shape: vec![1, frames, BINS],
                        element_type: iree::FLOAT_32,
                        encoding_type: iree::DENSE_ROW_MAJOR,
                        bytes,
                    })],
                },
                Control::default(),
            )?
            .downcast::<Vec<iree::Value>>()
            .map_err(|_| Error::Unsupported("BEATs native IREE result"))?;
        check_stop(stop)?;
        if output.len() != 1 {
            return Err(Error::Unsupported("BEATs expects one output tensor"));
        }
        let Some(iree::Value::Buffer(buffer)) = output.into_iter().next() else {
            return Err(Error::Unsupported("BEATs output tensor"));
        };
        if buffer.shape() != [1, 527] || buffer.element_type() != iree::FLOAT_32 {
            return Err(Error::Unsupported("BEATs expected 527 FP32 probabilities"));
        }
        let bytes = buffer.read_bytes()?;
        if bytes.len() != 527 * 4 {
            return Err(Error::Unsupported("BEATs probability tensor length"));
        }
        let mut values = serde_json::Map::new();
        for (name, index) in LABELS {
            let p = f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(Error::Unsupported("invalid native BEATs probability"));
            }
            values.insert(name.into(), json!(p));
        }
        Ok(json!({"capability":CAPABILITY,"result":values}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn beats_preserves_production_window_and_sample_scale() {
        let short = model_samples(&[0.5, -0.5]).unwrap();
        assert_eq!(short.len(), MIN_SAMPLES);
        assert_eq!(&short[..4], &[16384.0, -16384.0, 16384.0, -16384.0]);
        let mut long = vec![0.25; MAX_SAMPLES + 2];
        long[0] = 1.0;
        long[MAX_SAMPLES + 1] = -1.0;
        let middle = model_samples(&long).unwrap();
        assert_eq!(middle.len(), MAX_SAMPLES);
        assert!(middle.iter().all(|&x| x == 8192.0));
        assert!(model_samples(&[]).is_err());
        assert!(model_samples(&[f32::NAN]).is_err());
    }
}
