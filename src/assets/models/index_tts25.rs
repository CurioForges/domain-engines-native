//! Fixed IndexTTS2.5 asset. All native parameters stay inside this model.
use super::{read_text, wave};
use crate::{
    Backend, Control, Device, DeviceUse, Event, Execution, Load, Prepare, StopToken,
    assets::{
        Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
        Plan, Result, Route, RunError, Services, Source, scheduler::check_stop,
    },
    audio_cpp::{self, Audio, Input, LoadOptions, Mode, NativeResult, SessionOptions, StreamAudio},
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Mutex};

pub struct IndexTts25 {
    description: Description,
    source: Source,
    driver: &'static str,
    language: String,
    segment_tokens: u32,
}

impl IndexTts25 {
    pub fn q8_0(
        source: Source,
        driver: &'static str,
        language: String,
        segment_tokens: u32,
    ) -> Result<Self> {
        if !(1..=600).contains(&segment_tokens) {
            return Err(Error::UnsupportedCondition(
                "IndexTTS2.5 deployment segment token budget",
            ));
        }
        if !["auto", "zh", "en", "ja", "es", "ar"].contains(&language.as_str()) {
            return Err(Error::UnsupportedCondition(
                "IndexTTS2.5 deployment language",
            ));
        }
        Ok(Self {
            description: Description {
                model: "indextts/2.5-q8_0".into(),
                revision: "audio.cpp-gguf@0dc9c9307387635eb7731ae879671026c6994824".into(),
                weight_precision: "Q8_0".into(),
                capabilities: [Delivery::Single, Delivery::Stream].into_iter().map(|delivery| Capability {
                    route: Route { business: Business::Audio, delivery },
                    session: false,
                    intent: Some("generate"),
                    conditions: Some(json!({
                        "references":{"min":1,"max":2,"ordered_roles":["speaker","emotion"],"mime_type":"audio/wav","sample_formats":["pcm_s16le","float32"],"channels":[1,2]},
                        "language":language,
                        "stream_unit":"completed native text segment"
                    })),
                    special: None,
                }).collect(),
            },
            source,
            driver,
            language,
            segment_tokens,
        })
    }

    fn load_options() -> LoadOptions {
        LoadOptions {
            family_hint: Some("index_tts2".into()),
            ..Default::default()
        }
    }

    fn session_options(mode: Mode) -> SessionOptions {
        SessionOptions {
            task: "tts".into(),
            mode,
            threads: 4,
            options: Default::default(),
        }
    }

    pub fn gpu_load_config(&self) -> Value {
        json!({"model":self.description.model,"revision":self.description.revision,
            "weight_precision":self.description.weight_precision,"backend":self.backend(),
            "driver":self.driver,"load":Self::load_options(),"language":self.language,"segment_tokens":self.segment_tokens,
            "sessions":[Self::session_options(Mode::Offline),Self::session_options(Mode::Streaming)]
        })
    }
}

impl Adapter for IndexTts25 {
    fn description(&self) -> &Description {
        &self.description
    }
    fn backend(&self) -> &'static str {
        "audio.cpp"
    }
    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        devices
            .iter()
            .filter(|device| device.selection == DeviceUse::Offload && device.driver == self.driver)
            .map(|device| Plan {
                devices: vec![DeviceDemand::confirm_gpu(device.id.clone())],
                split: None,
            })
            .collect()
    }
    fn open(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        route: Route,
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
        let mode = if route.delivery == Delivery::Stream {
            Mode::Streaming
        } else {
            Mode::Offline
        };
        let execution = loaded.prepare(Prepare {
            devices: std::slice::from_ref(&plan.devices[0].device),
            options: &Self::session_options(mode),
        })?;
        Ok(Box::new(TtsContext {
            execution,
            mode,
            language: self.language.clone(),
            segment_tokens: self.segment_tokens,
        }))
    }
}

struct TtsContext {
    execution: Box<dyn Execution>,
    mode: Mode,
    language: String,
    segment_tokens: u32,
}

impl Context for TtsContext {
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
        emit: Option<&Emit>,
        stop: &StopToken,
        services: &Services,
    ) -> std::result::Result<Value, RunError> {
        self.generate(&input, emit, stop, services)
            .map_err(RunError::changed)
    }
}

fn publish(audio: Audio<'_>, services: &Services) -> Result<Value> {
    let (Some(stage), Some(publish)) = (&services.stage, &services.publish) else {
        return Err(Error::OutputPublishFailed(
            "C4 output service unavailable".into(),
        ));
    };
    let staging = stage()?;
    let basename = Path::new(&staging)
        .file_stem()
        .and_then(|name| name.to_str())
        .ok_or_else(|| Error::OutputPublishFailed("invalid C4 staging name".into()))?;
    let frames = wave::write_float(&staging, audio)?;
    let file = publish(&format!("tts/{basename}.wav"), &staging)?;
    Ok(
        json!({"file":file,"mime_type":"audio/wav","duration_ms":frames*1000/audio.sample_rate as u64,
        "sample_rate_hz":audio.sample_rate,"channels":audio.channels}),
    )
}

fn load_reference(file: &Value) -> Result<wave::Pcm> {
    let path = file["access_path"]
        .as_str()
        .ok_or(Error::InvalidInput("C4 reference audio"))?;
    wave::read_pcm(
        &fs::read(path).map_err(Error::InputUnreadable)?,
        None,
        true,
        &[1, 2],
        "IndexTTS2.5 expects a WAV reference",
        "IndexTTS2.5 reference requires PCM16 or IEEE float32 mono/stereo WAV",
    )
}

impl TtsContext {
    fn generate(
        &mut self,
        input: &Value,
        emit: Option<&Emit>,
        stop: &StopToken,
        services: &Services,
    ) -> Result<Value> {
        if services.stage.is_none() || services.publish.is_none() {
            return Err(Error::OutputPublishFailed(
                "C4 output service unavailable".into(),
            ));
        }
        let text = read_text(&input["input"]["prompt"])?;
        if text.trim().is_empty() {
            return Err(Error::InvalidInput("empty TTS text"));
        }
        let references = input["input"]["references"].as_array()
            .filter(|refs| (1..=2).contains(&refs.len()))
            .ok_or(Error::UnsupportedCondition("IndexTTS2.5 requires one speaker reference and accepts one optional emotion reference"))?;
        let mut request = audio_cpp::Request::new()?;
        request.set_text(&text, Some(&self.language))?;
        request.set_option("text_chunk_tokens", &self.segment_tokens.to_string())?;
        let speaker = load_reference(&references[0])?;
        request.set_voice_audio(Audio {
            samples: &speaker.samples,
            sample_rate: speaker.sample_rate,
            channels: speaker.channels,
        })?;
        if let Some(reference) = references.get(1) {
            let emotion = load_reference(reference)?;
            request.set_audio(Audio {
                samples: &emotion.samples,
                sample_rate: emotion.sample_rate,
                channels: emotion.channels,
            })?;
        }
        drop(speaker);
        check_stop(stop)?;
        match self.mode {
            Mode::Offline => {
                let result = self
                    .execution
                    .execute(&Input::Run(request), Control::default())?
                    .downcast::<NativeResult>()
                    .map_err(|_| Error::Unsupported("native TTS result"))?;
                check_stop(stop)?;
                let view = result.view();
                let audio = view
                    .audio()?
                    .ok_or(Error::Unsupported("native TTS returned no audio"))?;
                let artifact = publish(audio, services)?;
                Ok(json!({"intent":"generate","artifacts":[artifact]}))
            }
            Mode::Streaming => {
                let emit = emit.ok_or(Error::InvalidInput("stream consumer unavailable"))?;
                let delivery = Mutex::new((0u64, None::<Error>));
                let observe = |event: Event<'_>| {
                    let Event::Output(output) = event else { return };
                    let mut delivery = delivery.lock().unwrap();
                    if delivery.1.is_some() {
                        return;
                    }
                    let result = (|| {
                        check_stop(stop)?;
                        let audio = output
                            .downcast_ref::<StreamAudio>()
                            .ok_or(Error::Unsupported("native TTS stream audio"))?;
                        let artifact = publish(audio.as_audio(), services)?;
                        emit(json!({"kind":"artifact","artifact":artifact}))?;
                        Ok(())
                    })();
                    match result {
                        Ok(()) => delivery.0 += 1,
                        Err(error) => delivery.1 = Some(error),
                    }
                };
                // Native audio.cpp pushes a completed segment synchronously during Start.
                // It supplies no abort callback; after cancellation/error skip further
                // delivery and await the actual native return before dropping its session.
                self.execution.execute(
                    &Input::Start(Some(request)),
                    Control {
                        stop: None,
                        observer: Some(&observe),
                    },
                )?;
                self.execution.execute(&Input::Finish, Control::default())?;
                let (count, error) = delivery.into_inner().unwrap();
                if let Some(error) = error {
                    return Err(error);
                }
                check_stop(stop)?;
                if count == 0 {
                    return Err(Error::Unsupported("native TTS produced no streamed audio"));
                }
                Ok(json!({"intent":"generate","artifact_count": count}))
            }
        }
    }
}
