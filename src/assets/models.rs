//! Native model adapters for the asset catalog.
use super::{
    Adapter, Business, Capability, Context, Delivery, Description, DeviceDemand, Emit, Error,
    Observation, Plan, Result, Route, RunError, Services, Source, scheduler::check_stop,
};
use crate::{
    Backend, Control, Device, DeviceUse, Event, Execution, GpuOffload, Load, Loaded, OffloadSplit,
    Prepare, Stop, StopToken, llama, whisper,
};
use serde_json::{Value, json};

/// Asset configuration. These settings are never supplied in a business call.
pub struct LlamaText {
    pub description: Description,
    pub source: Source,
    pub placement: LlamaPlacement,
    pub model: llama::ModelOptions,
    pub context: llama::ContextOptions,
    pub max_output_tokens: usize,
    pub sampler: llama::Sampler,
    pub template: TextTemplate,
}

pub enum LlamaPlacement {
    Cpu {
        bytes: u64,
    },
    Gpu {
        driver: String,
        bytes_per_device: Vec<u64>,
        split: Option<OffloadSplit>,
    },
}

pub enum TextTemplate {
    Plain,
    ChatMl,
}

impl Adapter for LlamaText {
    fn description(&self) -> &Description {
        &self.description
    }

    fn backend(&self) -> &'static str {
        "llama.cpp"
    }

    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        match &self.placement {
            LlamaPlacement::Cpu { bytes } => devices
                .iter()
                .filter(|device| device.selection == DeviceUse::Host)
                .map(|device| Plan {
                    devices: vec![DeviceDemand {
                        device: device.id.clone(),
                        bytes: *bytes,
                    }],
                    split: None,
                })
                .collect(),
            LlamaPlacement::Gpu {
                driver,
                bytes_per_device,
                split,
            } => {
                let candidates = devices
                    .iter()
                    .filter(|device| {
                        device.driver == *driver && device.selection == DeviceUse::Offload
                    })
                    .collect::<Vec<_>>();
                let count = bytes_per_device.len();
                if count == 0 || (count > 1) != split.is_some() {
                    return vec![];
                }
                let build = |devices: &[&Device]| Plan {
                    devices: devices
                        .iter()
                        .zip(bytes_per_device.iter())
                        .map(|(device, bytes)| DeviceDemand {
                            device: device.id.clone(),
                            bytes: *bytes,
                        })
                        .collect(),
                    split: *split,
                };
                if *split == Some(OffloadSplit::Row) {
                    // The pinned row buffer assigns weights by native ordinal.
                    candidates.get(..count).into_iter().map(build).collect()
                } else {
                    let mut plans = Vec::new();
                    combinations(&candidates, count, &mut Vec::new(), &mut |chosen| {
                        plans.push(build(chosen))
                    });
                    plans
                }
            }
        }
    }

    fn open(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        stop: &StopToken,
    ) -> Result<Box<dyn Context>> {
        self.open_observed(backend, plan, stop, &Services::default())
    }

    fn open_observed(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        stop: &StopToken,
        services: &Services,
    ) -> Result<Box<dyn Context>> {
        let limit = self
            .context
            .n_ctx
            .ok_or(Error::InvalidInput("asset context capacity"))? as usize;
        if limit == 0 || limit > i32::MAX as usize || self.max_output_tokens == 0 {
            return Err(Error::InvalidInput("asset text execution limits"));
        }
        let devices = plan
            .devices
            .iter()
            .map(|device| device.device.clone())
            .collect::<Vec<_>>();
        let offload = match self.placement {
            LlamaPlacement::Cpu { .. } => None,
            LlamaPlacement::Gpu { .. } => {
                Some(plan.split.map_or(GpuOffload::Single, GpuOffload::Split))
            }
        };
        let observe = |event: Event<'_>| {
            if let Event::LoadFraction(fraction) = event {
                services.observe(Observation::LoadFraction(fraction));
            }
        };
        let loaded = backend.load_selected(
            Load {
                artifact: self.source.native(),
                devices: &devices,
                options: &self.model,
            },
            offload,
            Control {
                stop: Some(stop),
                observer: services.observe.as_ref().map(|_| &observe as _),
            },
        )?;
        check_stop(stop)?;
        let facts = loaded.facts()?;
        let decode = facts
            .operations
            .iter()
            .find(|op| op.name == "decode")
            .ok_or(Error::Unsupported("asset has no native text decoder"))?;
        let execution = loaded.prepare(Prepare {
            devices: &[],
            options: &self.context,
        })?;
        Ok(Box::new(LlamaContext {
            execution,
            _loaded: loaded,
            stop: decode.stop,
            position: 0,
            limit,
            batch: self.context.n_batch.unwrap_or(512) as usize,
            max_tokens: self.max_output_tokens,
            sampler: self.sampler,
            chat: matches!(self.template, TextTemplate::ChatMl),
        }))
    }
}

fn combinations<'a>(
    candidates: &[&'a Device],
    count: usize,
    selected: &mut Vec<&'a Device>,
    visit: &mut impl FnMut(&[&'a Device]),
) {
    if count == 0 {
        visit(selected);
    } else if candidates.len() >= count {
        for index in 0..=candidates.len() - count {
            selected.push(candidates[index]);
            combinations(&candidates[index + 1..], count - 1, selected, visit);
            selected.pop();
        }
    }
}

struct LlamaContext {
    execution: Box<dyn Execution>,
    _loaded: Box<dyn Loaded>,
    stop: Stop,
    position: usize,
    limit: usize,
    batch: usize,
    max_tokens: usize,
    sampler: llama::Sampler,
    chat: bool,
}

impl LlamaContext {
    fn native(&mut self, input: &llama::Input, stop: Option<&StopToken>) -> Result<llama::Output> {
        let output = self.execution.execute(
            input,
            Control {
                stop,
                observer: None,
            },
        )?;
        output
            .downcast::<llama::Output>()
            .map(|value| *value)
            .map_err(|_| Error::Unsupported("native llama output"))
    }

    fn tokenize(&mut self, text: Vec<u8>, first: bool) -> Result<Vec<i32>> {
        let input = llama::Input::Tokenize {
            text,
            add_special: first && !self.chat,
            parse_special: self.chat,
        };
        let llama::Output::Tokens(tokens) = self.native(&input, None)? else {
            return Err(Error::Unsupported("native llama tokenizer output"));
        };
        Ok(tokens)
    }

    fn decode(
        &mut self,
        tokens: &[i32],
        sample: bool,
        stop: &StopToken,
        changed: &mut bool,
    ) -> Result<Option<(i32, bool)>> {
        check_stop(stop)?;
        let end = self.position + tokens.len();
        let input = llama::Input::Batch {
            encode: false,
            batch: llama::Batch {
                data: llama::BatchData::Tokens(tokens.to_vec()),
                positions: (self.position..end).map(|pos| pos as i32).collect(),
                sequence_ids: vec![],
                output: vec![],
            },
            read: llama::Read::None,
            sample: sample.then_some(self.sampler),
        };
        let native_stop = (self.stop != Stop::Unsupported).then_some(stop);
        *changed = true;
        let llama::Output::Batch { token, .. } = self.native(&input, native_stop)? else {
            return Err(Error::Unsupported("native llama decode output"));
        };
        self.position = end;
        check_stop(stop)?;
        Ok(token)
    }

    fn generate(
        &mut self,
        tokens: &[i32],
        ending: &[i32],
        intent: &str,
        emit: Option<&Emit>,
        stop: &StopToken,
        changed: &mut bool,
    ) -> Result<Value> {
        let batches = tokens.chunks(self.batch);
        let count = batches.len();
        let mut next = None;
        for (index, batch) in batches.enumerate() {
            next = self.decode(batch, index + 1 == count, stop, changed)?;
        }
        let mut output = String::new();
        let mut bytes = Vec::new();
        let mut chunks = 0;
        for index in 0..self.max_tokens {
            let (token, end) = next.ok_or(Error::Unsupported("native llama sampler output"))?;
            if end {
                self.decode(&[token], false, stop, changed)?;
                break;
            }
            let llama::Output::Bytes(piece) = self.native(
                &llama::Input::TokenPiece {
                    token,
                    lstrip: 0,
                    special: false,
                },
                None,
            )?
            else {
                return Err(Error::Unsupported("native llama token piece"));
            };
            bytes.extend_from_slice(&piece);
            let valid = match std::str::from_utf8(&bytes) {
                Ok(_) => bytes.len(),
                Err(error) if error.error_len().is_none() => error.valid_up_to(),
                Err(_) => return Err(Error::Unsupported("generated text is not UTF-8")),
            };
            if valid != 0 {
                let text = std::str::from_utf8(&bytes[..valid]).expect("UTF-8 prefix");
                if let Some(emit) = emit {
                    check_stop(stop)?;
                    emit(json!({"kind":"text_delta","text":text}))?;
                    chunks += 1;
                } else {
                    output.push_str(text);
                }
                bytes.drain(..valid);
            }
            let more = index + 1 < self.max_tokens;
            next = self.decode(&[token], more, stop, changed)?;
            if !more && !ending.is_empty() {
                self.decode(ending, false, stop, changed)?;
            }
        }
        if !bytes.is_empty() {
            return Err(Error::Unsupported(
                "generated text ends in incomplete UTF-8",
            ));
        }
        Ok(if emit.is_some() {
            json!({"intent":intent,"text_chunk_count":chunks})
        } else {
            json!({"intent":intent,"text":output})
        })
    }
}

impl Context for LlamaContext {
    fn execute(
        &mut self,
        input: Value,
        emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        let (intent, prompt) = text_prompt(&input).map_err(RunError::unchanged)?;
        check_stop(stop).map_err(RunError::unchanged)?;
        let formatted = if self.chat {
            let boundary = if self.position == 0 { "" } else { "\n" };
            format!("{boundary}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        } else {
            prompt
        };
        let tokens = self
            .tokenize(formatted.into_bytes(), self.position == 0)
            .map_err(RunError::unchanged)?;
        let ending = if self.chat {
            self.tokenize(b"<|im_end|>".to_vec(), false)
                .map_err(RunError::unchanged)?
        } else {
            vec![]
        };
        if tokens.is_empty() || self.batch == 0 {
            return Err(RunError::unchanged(Error::InvalidInput(
                "empty text token batch",
            )));
        }
        let needed = tokens
            .len()
            .saturating_add(self.max_tokens)
            .saturating_add(ending.len());
        let remaining = self.limit - self.position;
        if needed > remaining {
            return Err(RunError::unchanged(Error::ContextCapacity {
                required: needed,
                remaining,
            }));
        }
        let mut changed = false;
        self.generate(&tokens, &ending, intent, emit, stop, &mut changed)
            .map_err(|error| RunError {
                error,
                resumable: !changed,
            })
    }
}

fn text_prompt(input: &Value) -> Result<(&str, String)> {
    let data = &input["input"];
    let intent = input["intent"]
        .as_str()
        .ok_or(Error::InvalidInput("text intent"))?;
    let prompt = read_text(&data["prompt"])?;
    let mut parts = Vec::new();
    if let Some(context) = data.get("context") {
        parts.push(read_text(context)?);
    }
    match intent {
        "generate" => {
            if let Some(source) = data.get("source_text") {
                let language = input["conditions"]["target_language"]
                    .as_str()
                    .ok_or(Error::InvalidInput("translation target language"))?;
                parts.push(format!("Target language: {language}"));
                parts.push(read_text(source)?);
            }
        }
        "understand" => parts.push(read_text(&data["text"])?),
        _ => return Err(Error::Unsupported("text intent")),
    }
    parts.push(prompt);
    Ok((intent, parts.join("\n\n")))
}

fn read_text(value: &Value) -> Result<String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    let path = value["access_path"]
        .as_str()
        .ok_or(Error::InvalidInput("text or C4 UTF-8 file"))?;
    std::fs::read_to_string(path).map_err(Error::InputUnreadable)
}

/// Speech recognition on a Whisper asset. The input prompt is the native
/// transcription hint. The adapter accepts the WAV format the backend uses.
pub struct WhisperAudio {
    pub description: Description,
    pub source: Source,
    pub placement: WhisperPlacement,
    pub model: whisper::ModelOptions,
    pub options: whisper::FullOptions,
}

pub enum WhisperPlacement {
    Cpu { bytes: u64 },
    Cuda { bytes: u64 },
}

impl WhisperAudio {
    pub fn tiny_en_q5_1(source: Source) -> Self {
        Self {
            description: whisper_description("whisper/tiny-en-q5", "tiny.en", "Q5_1", "en"),
            source,
            placement: WhisperPlacement::Cpu {
                bytes: 256 * 1024 * 1024,
            },
            model: whisper::ModelOptions {
                flash_attn: Some(false),
            },
            options: whisper::FullOptions {
                n_threads: Some(2),
                ..Default::default()
            },
        }
    }

    pub fn large_v3_q5_0(source: Source, cuda: bool) -> Self {
        const WORKING_BYTES: u64 = 3 * 1024 * 1024 * 1024;
        Self {
            description: whisper_description("whisper/large-v3-q5_0", "large-v3", "Q5_0", "auto"),
            source,
            placement: if cuda {
                WhisperPlacement::Cuda {
                    bytes: WORKING_BYTES,
                }
            } else {
                WhisperPlacement::Cpu {
                    bytes: WORKING_BYTES,
                }
            },
            model: whisper::ModelOptions {
                flash_attn: Some(cuda),
            },
            options: whisper::FullOptions {
                n_threads: Some(6),
                language: Some("auto".into()),
                temperature_inc: Some(0.0),
                ..Default::default()
            },
        }
    }
}

fn whisper_description(
    model: &str,
    revision: &str,
    precision: &str,
    language: &str,
) -> Description {
    let conditions = json!({
        "audio": {"format": "WAV PCM16", "channels": 1, "sample_rate_hz": whisper::SAMPLE_RATE},
        "language": language
    });
    Description {
        model: model.into(),
        revision: revision.into(),
        weight_precision: precision.into(),
        capabilities: [Delivery::Single, Delivery::Stream]
            .into_iter()
            .map(|delivery| Capability {
                route: Route {
                    business: Business::Audio,
                    delivery,
                },
                session: false,
                intent: Some("understand"),
                conditions: Some(conditions.clone()),
                special: None,
            })
            .collect(),
    }
}

impl Adapter for WhisperAudio {
    fn description(&self) -> &Description {
        &self.description
    }

    fn backend(&self) -> &'static str {
        "whisper.cpp"
    }

    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        let (selection, bytes) = match self.placement {
            WhisperPlacement::Cpu { bytes } => (DeviceUse::Host, bytes),
            WhisperPlacement::Cuda { bytes } => (DeviceUse::Offload, bytes),
        };
        devices
            .iter()
            .filter(|device| {
                device.selection == selection
                    && (selection == DeviceUse::Host || device.driver == "CUDA")
            })
            .map(|device| Plan {
                devices: vec![DeviceDemand {
                    device: device.id.clone(),
                    bytes,
                }],
                split: None,
            })
            .collect()
    }

    fn open(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        stop: &StopToken,
    ) -> Result<Box<dyn Context>> {
        let device = &plan.devices[0].device;
        let loaded = backend.load_selected(
            Load {
                artifact: self.source.native(),
                devices: std::slice::from_ref(device),
                options: &self.model,
            },
            None,
            Control {
                stop: Some(stop),
                observer: None,
            },
        )?;
        check_stop(stop)?;
        let execution = loaded.prepare(Prepare {
            devices: &[],
            options: &(),
        })?;
        Ok(Box::new(WhisperContext {
            execution,
            _loaded: loaded,
            options: self.options.clone(),
        }))
    }
}

struct WhisperContext {
    execution: Box<dyn Execution>,
    _loaded: Box<dyn Loaded>,
    options: whisper::FullOptions,
}

impl Context for WhisperContext {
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
        if input["intent"] != "understand" {
            return Err(RunError::unchanged(Error::Unsupported(
                "Whisper speech recognition intent",
            )));
        }
        let audio = input["input"]["audio"]["access_path"]
            .as_str()
            .ok_or_else(|| RunError::unchanged(Error::InvalidInput("C4 audio file")))?;
        let bytes = std::fs::read(audio)
            .map_err(Error::InputUnreadable)
            .map_err(RunError::unchanged)?;
        let samples = wave_samples(&bytes).map_err(RunError::unchanged)?;
        let hint = read_text(&input["input"]["prompt"]).map_err(RunError::unchanged)?;
        let options = whisper::FullOptions {
            initial_prompt: Some(hint),
            no_context: Some(true),
            ..self.options.clone()
        };
        let output_stop = StopToken::default();
        let stop = StopToken::either(Some(stop), Some(&output_stop)).expect("Whisper stop");
        let emit_result = std::sync::Mutex::new(Ok(()));
        let observe = |event: Event<'_>| {
            if let Event::RunPercent(percent) = event {
                services.observe(Observation::RunPercent(percent));
            }
            if let (Event::Output(output), Some(emit)) = (event, emit)
                && let Some(segment) = output.downcast_ref::<whisper::Segment>()
                && !stop.requested()
            {
                let mut result = emit_result.lock().unwrap();
                if result.is_ok() {
                    *result =
                        emit(json!({"kind":"transcript_segment","segment":segment_json(segment)}));
                    if result.is_err() {
                        output_stop.request();
                    }
                }
            }
        };
        let output = self.execution.execute(
            &whisper::Input {
                samples,
                params: options,
            },
            Control {
                stop: Some(&stop),
                observer: (emit.is_some() || services.observe.is_some()).then_some(&observe),
            },
        );
        emit_result
            .into_inner()
            .unwrap()
            .map_err(RunError::changed)?;
        let output = output
            .map_err(RunError::changed)?
            .downcast::<whisper::Output>()
            .map_err(|_| RunError::changed(Error::Unsupported("native Whisper output")))?;
        if emit.is_some() {
            Ok(
                json!({"intent":"understand","text_chunk_count":0,"segment_count":output.segments.len()}),
            )
        } else {
            let text: String = output
                .segments
                .iter()
                .map(|segment| segment.text.as_str())
                .collect();
            let segments = output.segments.iter().map(segment_json).collect::<Vec<_>>();
            Ok(json!({"intent":"understand","text":text,"segments":segments}))
        }
    }
}

fn segment_json(segment: &whisper::Segment) -> Value {
    json!({"start_ms":segment.t0 * 10,"end_ms":segment.t1 * 10,"text":segment.text})
}

fn wave_samples(wav: &[u8]) -> Result<Vec<f32>> {
    if wav.get(..4) != Some(b"RIFF") || wav.get(8..12) != Some(b"WAVE") {
        return Err(Error::UnsupportedCondition(
            "Whisper input expects a PCM WAV",
        ));
    }
    let mut rest = &wav[12..];
    let mut format = None;
    let mut data = None;
    while let Some((header, chunks)) = rest.split_at_checked(8) {
        let len = u32::from_le_bytes(header[4..].try_into().expect("chunk size")) as usize;
        let Some((chunk, tail)) = chunks.split_at_checked(len) else {
            return Err(Error::InvalidInput("truncated WAV chunk"));
        };
        match &header[..4] {
            b"fmt " => format = Some(chunk),
            b"data" => data = Some(chunk),
            _ => {}
        }
        if format.is_some() && data.is_some() {
            break;
        }
        rest = tail
            .get(len % 2..)
            .ok_or(Error::InvalidInput("WAV chunk padding"))?;
    }
    let format = format
        .and_then(|chunk| chunk.get(..16))
        .ok_or(Error::InvalidInput("WAV format"))?;
    let data = data.ok_or(Error::InvalidInput("WAV samples"))?;
    if format[..4] != [1, 0, 1, 0]
        || format[4..8] != whisper::SAMPLE_RATE.to_le_bytes()
        || format[14..16] != [16, 0]
    {
        return Err(Error::UnsupportedCondition(
            "Whisper requires 16 kHz mono PCM16 WAV",
        ));
    }
    if data.is_empty() || data.len() % 2 != 0 {
        return Err(Error::InvalidInput("incomplete WAV samples"));
    }
    Ok(data
        .chunks_exact(2)
        .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0)
        .collect())
}
