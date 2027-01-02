use super::wave;
use crate::{
    Backend, Control, Device, DeviceUse, Execution, Load, Prepare, StopToken,
    assets::{
        Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
        Plan, Result, Route, RunError, Services, Source, SpecialCapability, scheduler::check_stop,
    },
    audio_cpp::{self, Audio, Input, LoadOptions, Mode, NativeResult, SessionOptions},
};
use serde_json::{Value, json};
use std::{fs, path::Path};

const CAPABILITY: &str = "audio-separation";
struct SeparationSpec {
    family: &'static str,
    model: &'static str,
    revision: &'static str,
    precision: &'static str,
    rate: u32,
    input_channels: &'static [u16],
    output_channels: &'static [u16],
    stems: &'static [&'static str],
}

const HTDEMUCS: SeparationSpec = SeparationSpec {
    family: "htdemucs",
    model: "htdemucs/955717e8-q8_0",
    revision: "955717e8-8726e21a",
    precision: "Q8_0",
    rate: 44_100,
    input_channels: &[1, 2],
    output_channels: &[1, 2],
    stems: &["drums", "bass", "other", "vocals"],
};
const MOSSFORMER2: SeparationSpec = SeparationSpec {
    family: "mossformer2",
    model: "mossformer2/ss-16k-f32",
    revision: "audio.cpp-gguf@0dc9c9307387635eb7731ae879671026c6994824",
    precision: "F32",
    rate: 16_000,
    input_channels: &[1, 2],
    output_channels: &[1],
    stems: &["speaker_1", "speaker_2"],
};
const WORKSPACE_BYTES: u64 = 3 * 1024 * 1024 * 1024;

pub struct AudioSeparation {
    spec: &'static SeparationSpec,
    description: Description,
    source: Source,
    gpu_driver: Option<&'static str>,
}

impl AudioSeparation {
    pub fn htdemucs_q8_0(source: Source) -> Self {
        Self::new(&HTDEMUCS, source)
    }

    pub fn mossformer2_ss_16k_f32(source: Source) -> Self {
        Self::new(&MOSSFORMER2, source)
    }

    fn new(spec: &'static SeparationSpec, source: Source) -> Self {
        let c4 = json!({
            "type":"object",
            "required":["owner","virtual_path","access_path","size","file_type","created_at","updated_at"],
            "properties":{
                "owner":{"type":"string","minLength":1},
                "virtual_path":{"type":"string","minLength":1},
                "access_path":{"type":"string","minLength":1},
                "size":{"type":"integer","minimum":0},
                "file_type":{"type":"string"},
                "created_at":{"type":"integer","minimum":0},
                "updated_at":{"type":"integer","minimum":0}
            },
            "additionalProperties":false,"x-atelier-c4":true
        });
        Self {
            description: Description {
                model: spec.model.into(),
                revision: spec.revision.into(),
                weight_precision: spec.precision.into(),
                capabilities: vec![Capability {
                    route: Route {
                        business: Business::Inference,
                        delivery: Delivery::Single,
                    },
                    session: false,
                    intent: None,
                    conditions: Some(json!({
                        "mime_type":"audio/wav", "sample_format":"pcm_s16le",
                        "sample_rate_hz": spec.rate, "channels": spec.input_channels, "stems": spec.stems
                    })),
                    special: Some(SpecialCapability {
                        name: CAPABILITY.into(),
                        input_schema: json!({
                            "type":"object","required":["audio"],"additionalProperties":false,
                            "properties":{"audio":c4}
                        }),
                        result_schema: json!({
                            "type":"object","required":["stems"],"additionalProperties":false,
                            "properties":{"stems":{
                                "type":"array","minItems":spec.stems.len(),"maxItems":spec.stems.len(),
                                "items":{
                                    "type":"object","additionalProperties":false,
                                    "required":["stem","file","mime_type","duration_ms","sample_rate_hz","channels"],
                                    "properties":{
                                        "stem":{"enum":spec.stems},"file":c4,"mime_type":{"const":"audio/wav"},
                                        "duration_ms":{"type":"integer","minimum":0},
                                        "sample_rate_hz":{"const":spec.rate},"channels":{"enum":spec.output_channels}
                                    }
                                }
                            }}
                        }),
                        chunk_schema: None,
                    }),
                }],
            },
            spec,
            source,
            gpu_driver: None,
        }
    }

    pub fn on_gpu(mut self, driver: &'static str) -> Self {
        self.gpu_driver = Some(driver);
        self
    }

    pub fn gpu_load_config(&self) -> Option<Value> {
        Some(json!({
            "model":self.description.model,
            "revision":self.description.revision,
            "weight_precision":self.description.weight_precision,
            "backend":self.backend(),
            "driver":self.gpu_driver?,
            "load":self.load_options(),
            "session":self.session_options()
        }))
    }

    fn load_options(&self) -> LoadOptions {
        LoadOptions {
            family_hint: Some(self.spec.family.into()),
            ..Default::default()
        }
    }

    fn session_options(&self) -> SessionOptions {
        SessionOptions {
            task: "sep".into(),
            mode: Mode::Offline,
            threads: 4,
            options: if self.spec.family == "htdemucs" && self.gpu_driver.is_none() {
                [("htdemucs.weight_type".into(), "f32".into())].into()
            } else {
                Default::default()
            },
        }
    }
}

impl Adapter for AudioSeparation {
    fn description(&self) -> &Description {
        &self.description
    }

    fn backend(&self) -> &'static str {
        "audio.cpp"
    }

    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        devices
            .iter()
            .filter_map(|device| {
                let demand = match self.gpu_driver {
                    Some(driver)
                        if device.selection == DeviceUse::Offload && device.driver == driver =>
                    {
                        DeviceDemand::confirm_gpu(device.id.clone())
                    }
                    None if device.selection == DeviceUse::Host => {
                        DeviceDemand::eager(device.id.clone(), WORKSPACE_BYTES)
                    }
                    _ => return None,
                };
                Some(Plan {
                    devices: vec![demand],
                    split: None,
                })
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
                options: &self.load_options(),
            },
            Control::default(),
        )?;
        check_stop(stop)?;
        let execution = loaded
            .prepare(Prepare {
                devices: std::slice::from_ref(&plan.devices[0].device),
                options: &self.session_options(),
            })
            .map_err(|error| {
                if self.spec.family == "htdemucs"
                    && self.gpu_driver.is_some()
                    && matches!(
                        audio_cpp::session_runtime_detail(&error),
                        Some(
                            "failed to allocate HTDemucs graph buffer"
                                | "failed to allocate htdemucs.weights backend weight buffer"
                                | "failed to allocate htdemucs.constants constant tensor cache"
                        )
                    )
                {
                    Error::ResourceUnavailable
                } else {
                    error.into()
                }
            })?;
        // The native session holds the model and registry until session destruction.
        Ok(Box::new(Separation {
            execution,
            spec: self.spec,
        }))
    }
}

struct Separation {
    execution: Box<dyn Execution>,
    spec: &'static SeparationSpec,
}

impl Context for Separation {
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
        self.separate(&input, stop, services)
            .map_err(RunError::changed)
    }
}

impl Separation {
    fn separate(&mut self, input: &Value, stop: &StopToken, services: &Services) -> Result<Value> {
        let (Some(stage), Some(publish)) = (&services.stage, &services.publish) else {
            return Err(Error::OutputPublishFailed(
                "C4 output service unavailable".into(),
            ));
        };
        let path = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or(Error::InvalidInput("C4 audio file"))?;
        let wav = fs::read(path).map_err(Error::InputUnreadable)?;
        let wave = wave::read_pcm(
            &wav,
            Some(self.spec.rate),
            false,
            self.spec.input_channels,
            if self.spec.family == "htdemucs" {
                "HTDemucs expects a PCM WAV"
            } else {
                "MossFormer2 expects a PCM WAV"
            },
            if self.spec.family == "htdemucs" {
                "HTDemucs requires 44.1 kHz mono or stereo PCM16 WAV"
            } else {
                "MossFormer2 requires 16 kHz mono or stereo PCM16 WAV"
            },
        )?;
        let mut request = audio_cpp::Request::new()?;
        request.set_audio(Audio {
            samples: &wave.samples,
            sample_rate: wave.sample_rate,
            channels: wave.channels,
        })?;
        drop(wave);
        drop(wav);
        check_stop(stop)?;
        let result = self
            .execution
            .execute(&Input::Run(request), Control::default())?
            .downcast::<NativeResult>()
            .map_err(|_| Error::Unsupported("native separation output"))?;
        let view = result.view();
        let mut stems = Vec::new();
        let mut output_dir = None;
        for (name, audio) in view.named_audio()? {
            check_stop(stop)?;
            let staging = stage()?;
            let basename = Path::new(&staging)
                .file_stem()
                .and_then(|name| name.to_str())
                .ok_or_else(|| Error::OutputPublishFailed("invalid C4 staging name".into()))?;
            let output_dir = output_dir.get_or_insert_with(|| format!("separation/{basename}"));
            let frames = wave::write_float(&staging, audio)?;
            let file = publish(&format!("{output_dir}/{name}.wav"), &staging)?;
            stems.push(json!({
                "stem":name, "file":file, "mime_type":"audio/wav",
                "duration_ms":frames * 1000 / audio.sample_rate as u64,
                "sample_rate_hz":audio.sample_rate, "channels":audio.channels
            }));
        }
        Ok(json!({"capability":CAPABILITY,"result":{"stems":stems}}))
    }
}
