//! Nemotron 3 Diarization: native speaker activity and native speaker turns.
use super::{c4_schema, wave};
use crate::{
    Artifact, Backend, Control, Device, DeviceUse, Execution, Load, Prepare, StopToken,
    assets::{
        Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
        Plan, Result, Route, RunError, Services, SpecialCapability, scheduler::check_stop,
    },
    audio_cpp::{self, Audio, Input, LoadOptions, Mode, NativeResult, SessionOptions},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const MODEL: &str = "nemotron-3-diarization/bf16";
const CAPABILITY: &str = "speaker-diarization";
const RATE: u32 = 16000;
const HOP: u32 = 160;
const SPEAKERS: u32 = 8;

pub struct NemotronDiarization {
    description: Description,
    model_dir: PathBuf,
}
impl NemotronDiarization {
    pub fn bf16(model_dir: PathBuf) -> Self {
        Self {
            description: Description {
                model: MODEL.into(),
                revision: "nvidia/Nemotron-3-Diarization@723e19c601d99b7e58fba6a14e32153e0afe48d9"
                    .into(),
                weight_precision: "BF16".into(),
                capabilities: vec![Capability {
                    route: Route {
                        business: Business::Inference,
                        delivery: Delivery::Single,
                    },
                    session: false,
                    intent: None,
                    conditions: Some(
                        json!({"mime_type":"audio/wav","sample_rate_hz":RATE,"channels":[1],"sample_formats":["pcm_s16le","float32"],"speakers":SPEAKERS,"frame_hop_samples":HOP,"probability_tensor":"speaker_probabilities","probability_dtype":"F32","probability_format":"safetensors"}),
                    ),
                    special: Some(SpecialCapability {
                        name: CAPABILITY.into(),
                        input_schema: json!({"type":"object","required":["audio"],"additionalProperties":false,"properties":{"audio":c4_schema()}}),
                        result_schema: json!({"type":"object","required":["frame_sec","frames","speakers","probs","segments"],"additionalProperties":false,"properties":{
                            "frame_sec":{"const":0.01},
                            "frames":{"type":"integer","minimum":0},
                            "speakers":{"const":SPEAKERS},
                            "probs":c4_schema(),
                            "segments":{"type":"array","items":{"type":"array","minItems":3,"maxItems":3,"prefixItems":[{"type":"number","minimum":0},{"type":"number","minimum":0},{"type":"integer","minimum":0,"maximum":7}],"items":false}}
                        }}),
                        chunk_schema: None,
                    }),
                }],
            },
            model_dir,
        }
    }
    fn load_options() -> LoadOptions {
        LoadOptions {
            family_hint: Some("nemotron_3_diar".into()),
            ..Default::default()
        }
    }
    fn session_options() -> SessionOptions {
        SessionOptions {
            task: "diar".into(),
            mode: Mode::Offline,
            threads: 4,
            options: Default::default(),
        }
    }
    pub fn gpu_load_config(&self) -> Value {
        json!({"model":self.description.model,"revision":self.description.revision,"weight_precision":self.description.weight_precision,
          "backend":self.backend(),"driver":"CUDA","load":Self::load_options(),"session":Self::session_options()})
    }
}
impl Adapter for NemotronDiarization {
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
                artifact: Artifact::Directory(&self.model_dir),
                devices: &[],
                options: &Self::load_options(),
            },
            Control::default(),
        )?;
        check_stop(stop)?;
        let execution = loaded.prepare(Prepare {
            devices: std::slice::from_ref(&plan.devices[0].device),
            options: &Self::session_options(),
        })?;
        Ok(Box::new(Diarization { execution }))
    }
}
struct Diarization {
    execution: Box<dyn Execution>,
}
impl Context for Diarization {
    fn execute(
        &mut self,
        input: Value,
        emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        self.execute_with_services(input, emit, stop, &Services::default())
    }
    fn execute_with_services(
        &mut self,
        input: Value,
        _emit: Option<&Emit>,
        stop: &StopToken,
        services: &Services,
    ) -> std::result::Result<Value, RunError> {
        self.diarize(&input, stop, services)
            .map_err(RunError::changed)
    }
}
impl Diarization {
    fn diarize(&mut self, input: &Value, stop: &StopToken, services: &Services) -> Result<Value> {
        let (Some(stage), Some(publish)) = (&services.stage, &services.publish) else {
            return Err(Error::OutputPublishFailed(
                "C4 output service unavailable".into(),
            ));
        };
        let path = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let bytes = fs::read(path).map_err(Error::InputUnreadable)?;
        let pcm = wave::read_pcm(
            &bytes,
            Some(RATE),
            true,
            &[1],
            "Nemotron needs WAV audio",
            "Nemotron requires 16kHz mono PCM16 or float32 WAV",
        )?;
        if pcm.samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::InvalidInput("finite PCM samples"));
        }
        let mut request = audio_cpp::Request::new()?;
        request.set_audio(Audio {
            samples: &pcm.samples,
            sample_rate: pcm.sample_rate,
            channels: pcm.channels,
        })?;
        request.set_option("return_frame_probabilities", "true")?;
        drop(pcm);
        drop(bytes);
        check_stop(stop)?;
        let result = self
            .execution
            .execute(&Input::Run(request), Control::default())?
            .downcast::<NativeResult>()
            .map_err(|_| Error::Unsupported("native diarization output"))?;
        check_stop(stop)?;
        let view = result.view();
        let mut segments = Vec::new();
        for turn in view.speaker_turns()? {
            let speaker = turn
                .speaker_id
                .strip_prefix("speaker_")
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|s| *s < SPEAKERS)
                .ok_or(Error::Unsupported("native diarization speaker identity"))?;
            if turn.start_sample < 0 || turn.end_sample < turn.start_sample {
                return Err(Error::Unsupported("native diarization turn range"));
            }
            segments.push((turn.start_sample, turn.end_sample, speaker));
        }
        segments.sort_unstable();
        let segments: Vec<_> = segments
            .into_iter()
            .map(|(a, b, s)| json!([a as f64 / RATE as f64, b as f64 / RATE as f64, s]))
            .collect();
        let artifacts = view.artifacts()?;
        let artifact = artifacts
            .iter()
            .find(|a| a.id == "speaker_probabilities")
            .ok_or(Error::Unsupported("native frame probabilities missing"))?;
        let value = |name: &str| {
            artifact
                .metadata
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, v)| v.as_str())
        };
        let frames = value("frames")
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or(Error::Unsupported("native frame count"))?;
        if value("sample_rate") != Some("16000")
            || value("frame_hop_samples") != Some("160")
            || value("speakers") != Some("8")
            || value("extension") != Some("safetensors")
            || artifact.payload.is_empty()
        {
            return Err(Error::Unsupported("native probability artifact metadata"));
        }
        // The model's authoritative probabilities already have a standard
        // binary representation. Publish unchanged C4 data instead of expanding
        // potentially millions of floats into a message envelope.
        let staging = stage()?;
        let basename = Path::new(&staging)
            .file_stem()
            .and_then(|n| n.to_str())
            .ok_or_else(|| Error::OutputPublishFailed("invalid C4 staging name".into()))?;
        fs::write(&staging, artifact.payload)
            .map_err(|e| Error::OutputPublishFailed(e.to_string()))?;
        check_stop(stop)?;
        let file = publish(&format!("diarization/{basename}.safetensors"), &staging)?;
        Ok(
            json!({"capability":CAPABILITY,"result":{"frame_sec":0.01,"frames":frames,"speakers":SPEAKERS,"probs":file,"segments":segments}}),
        )
    }
}
