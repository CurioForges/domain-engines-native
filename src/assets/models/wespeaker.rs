//! WeSpeaker: native, independent clip embeddings; batches preserve input order.
use super::{c4_schema, wave};
use crate::{
    Backend, Control, Device, DeviceUse, Execution, Load, Prepare, StopToken,
    assets::{
        Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
        Plan, Result, Route, RunError, Source, SpecialCapability, scheduler::check_stop,
    },
    audio_cpp::{self, Audio, Input, LoadOptions, Mode, NativeResult, SessionOptions},
};
use serde_json::{Value, json};
use std::fs;

const MODEL: &str = "wespeaker/voxceleb-resnet34-lm-f32";
const CAPABILITY: &str = "speaker-embedding";
const DIM: usize = 256;

pub struct WeSpeaker {
    description: Description,
    source: Source,
}
impl WeSpeaker {
    pub fn f32(source: Source) -> Self {
        let vector =
            json!({"type":"array","minItems":DIM,"maxItems":DIM,"items":{"type":"number"}});
        Self {
            description: Description {
                model: MODEL.into(),
                revision: "pyannote/wespeaker-voxceleb-resnet34-LM@837717ddb9ff5507820346191109dc79c958d614".into(),
                weight_precision: "F32".into(),
                capabilities: vec![Capability {
                    route: Route { business: Business::Inference, delivery: Delivery::Single },
                    session: false, intent: None,
                    conditions: Some(json!({"mime_type":"audio/wav","sample_rate_hz":16000,"channels":[1],"sample_formats":["pcm_s16le","float32"],"clip_duration_seconds":[0.125,30],"embedding_dim":DIM,"normalization":"l2","batch_order":"input"})),
                    special: Some(SpecialCapability {
                        name: CAPABILITY.into(),
                        input_schema: json!({"type":"object","required":["audio"],"additionalProperties":false,"properties":{"audio":{"oneOf":[c4_schema(),{"type":"array","minItems":1,"items":c4_schema()}]}}}),
                        result_schema: json!({"oneOf":[{"type":"object","required":["embedding"],"additionalProperties":false,"properties":{"embedding":vector}},{"type":"object","required":["embeddings"],"additionalProperties":false,"properties":{"embeddings":{"type":"array","minItems":1,"items":vector}}}]}),
                        chunk_schema: None,
                    }),
                }],
            },
            source,
        }
    }
    fn load_options() -> LoadOptions {
        LoadOptions {
            family_hint: Some("wespeaker".into()),
            ..Default::default()
        }
    }
    fn session_options() -> SessionOptions {
        SessionOptions {
            task: "spk".into(),
            mode: Mode::Offline,
            threads: 4,
            options: Default::default(),
        }
    }
    pub fn gpu_load_config(&self) -> Value {
        json!({"model":MODEL,"revision":self.description.revision,"weight_precision":"F32","backend":self.backend(),"driver":"CUDA","load":Self::load_options(),"session":Self::session_options()})
    }
}
impl Adapter for WeSpeaker {
    fn description(&self) -> &Description {
        &self.description
    }
    fn backend(&self) -> &'static str {
        "audio.cpp"
    }
    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        devices
            .iter()
            .filter(|d| d.selection == DeviceUse::Offload && d.driver == "CUDA")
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
        let loaded = backend.load(
            Load {
                artifact: self.source.native(),
                devices: &[],
                options: &Self::load_options(),
            },
            Control::default(),
        )?;
        check_stop(stop)?;
        let execution = loaded
            .prepare(Prepare {
                devices: std::slice::from_ref(&plan.devices[0].device),
                options: &Self::session_options(),
            })
            .map_err(load_error)?;
        Ok(Box::new(Embedding { execution }))
    }
}
struct Embedding {
    execution: Box<dyn Execution>,
}
impl Context for Embedding {
    fn execute(
        &mut self,
        input: Value,
        _emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        let audio = &input["input"]["audio"];
        let response = if let Some(batch) = audio.as_array() {
            let values = batch
                .iter()
                .map(|clip| self.embed(clip, stop))
                .collect::<Result<Vec<_>>>()
                .map_err(RunError::changed)?;
            json!({"embeddings":values})
        } else {
            json!({"embedding":self.embed(audio,stop).map_err(RunError::changed)?})
        };
        Ok(json!({"capability":CAPABILITY,"result":response}))
    }
}
impl Embedding {
    fn embed(&mut self, clip: &Value, stop: &StopToken) -> Result<Vec<f32>> {
        check_stop(stop)?;
        let path = clip["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let bytes = fs::read(path).map_err(Error::InputUnreadable)?;
        let pcm = wave::read_pcm(
            &bytes,
            Some(16000),
            true,
            &[1],
            "WeSpeaker requires WAV",
            "WeSpeaker requires 16kHz mono PCM16 or float32 WAV",
        )?;
        if !(2000..=480000).contains(&pcm.samples.len()) {
            return Err(Error::UnsupportedCondition(
                "WeSpeaker clip length 0.125 to 30 seconds",
            ));
        }
        if pcm.samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::InvalidInput("finite PCM samples"));
        }
        let mut request = audio_cpp::Request::new()?;
        request.set_audio(Audio {
            samples: &pcm.samples,
            sample_rate: pcm.sample_rate,
            channels: pcm.channels,
        })?;
        let result = self
            .execution
            .execute(&Input::Run(request), Control::default())?
            .downcast::<NativeResult>()
            .map_err(|_| Error::Unsupported("native speaker embedding output"))?;
        check_stop(stop)?;
        let view = result.view();
        let artifacts = view.artifacts()?;
        let artifact = artifacts
            .iter()
            .find(|a| a.id == "speaker_embedding")
            .ok_or(Error::Unsupported("native speaker embedding missing"))?;
        let meta = |name: &str| {
            artifact
                .metadata
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        };
        if meta("embedding_dim") != Some("256")
            || meta("normalization") != Some("l2")
            || meta("source_family") != Some("wespeaker")
            || artifact.payload.len() != DIM * 4
        {
            return Err(Error::Unsupported("native speaker embedding metadata"));
        }
        // Native runtime already normalizes the vector. Decode unchanged F32 values.
        let vector = artifact
            .payload
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(vector)
    }
}

// The patched native session initializes its GPU weights during creation.
// Only the specific backend allocation failure is a resource wait condition;
// other native errors retain their original cause.
fn load_error(error: crate::Error) -> Error {
    if audio_cpp::session_runtime_detail(&error)
        == Some("failed to allocate wespeaker backend weight buffer")
    {
        Error::ResourceUnavailable
    } else {
        error.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_native_weight_allocation_failure_waits_for_resource() {
        let detail = "failed to allocate wespeaker backend weight buffer";
        // The pinned C ABI defines AUDIOCPP_ERR_RUNTIME = 4.
        assert!(matches!(
            load_error(crate::Error::native("audiocpp_session_create", 4, detail)),
            Error::ResourceUnavailable
        ));
        for error in [
            crate::Error::native("audiocpp_session_create", 4, "invalid encoder weight"),
            crate::Error::native("audiocpp_model_load", 4, detail),
            crate::Error::native("audiocpp_session_create", 3, detail),
        ] {
            assert!(matches!(load_error(error), Error::Native(_)));
        }
    }
}
