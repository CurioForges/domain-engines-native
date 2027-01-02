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

const FAMILY: &str = "htdemucs";
const CAPABILITY: &str = "audio-separation";
const RATE: u32 = 44_100;
const CHANNELS: [u16; 2] = [1, 2];
const STEMS: [&str; 4] = ["drums", "bass", "other", "vocals"];
const WORKSPACE_BYTES: u64 = 3 * 1024 * 1024 * 1024;

pub struct HTDemucs {
    description: Description,
    source: Source,
    gpu_driver: Option<&'static str>,
}

impl HTDemucs {
    pub fn q8_0(source: Source) -> Self {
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
                model: "htdemucs/955717e8-q8_0".into(),
                revision: "955717e8-8726e21a".into(),
                weight_precision: "Q8_0".into(),
                capabilities: vec![Capability {
                    route: Route {
                        business: Business::Inference,
                        delivery: Delivery::Single,
                    },
                    session: false,
                    intent: None,
                    conditions: Some(json!({
                        "mime_type":"audio/wav", "sample_format":"pcm_s16le",
                        "sample_rate_hz": RATE, "channels": CHANNELS, "stems": STEMS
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
                                "type":"array","minItems":STEMS.len(),"maxItems":STEMS.len(),
                                "items":{
                                    "type":"object","additionalProperties":false,
                                    "required":["stem","file","mime_type","duration_ms","sample_rate_hz","channels"],
                                    "properties":{
                                        "stem":{"enum":STEMS},"file":c4,"mime_type":{"const":"audio/wav"},
                                        "duration_ms":{"type":"integer","minimum":0},
                                        "sample_rate_hz":{"const":RATE},"channels":{"enum":CHANNELS}
                                    }
                                }
                            }}
                        }),
                        chunk_schema: None,
                    }),
                }],
            },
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
            "load":Self::load_options(),
            "session":self.session_options()
        }))
    }

    fn load_options() -> LoadOptions {
        LoadOptions {
            family_hint: Some(FAMILY.into()),
            ..Default::default()
        }
    }

    fn session_options(&self) -> SessionOptions {
        SessionOptions {
            task: "sep".into(),
            mode: Mode::Offline,
            threads: 4,
            options: if self.gpu_driver.is_none() {
                [("htdemucs.weight_type".into(), "f32".into())].into()
            } else {
                Default::default()
            },
        }
    }
}

impl Adapter for HTDemucs {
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
                options: &self.session_options(),
            })
            .map_err(|error| {
                if self.gpu_driver.is_some()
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
        Ok(Box::new(Separation(execution)))
    }
}

struct Separation(Box<dyn Execution>);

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
        let wave = wave::read_pcm16(
            &wav,
            RATE,
            &CHANNELS,
            "HTDemucs expects a PCM WAV",
            "HTDemucs requires 44.1 kHz mono or stereo PCM16 WAV",
        )?;
        let mut request = audio_cpp::Request::new()?;
        request.set_audio(Audio {
            samples: &wave.samples,
            sample_rate: RATE as i32,
            channels: wave.channels,
        })?;
        drop(wave);
        drop(wav);
        check_stop(stop)?;
        let result = self
            .0
            .execute(&Input::Run(request), Control::default())?
            .downcast::<NativeResult>()
            .map_err(|_| Error::Unsupported("native HTDemucs output"))?;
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
