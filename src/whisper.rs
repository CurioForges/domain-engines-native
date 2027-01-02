//! whisper.cpp model weights, independent decoder state and native full transcription.
use crate::{
    Artifact, ArtifactKind, Backend, Callback, Control, Delivery, Description, DeviceKind, Error,
    Event, Execution, Inventory, Load, Loaded, LoadedFacts, NativeOutput, Operation, Placement,
    Prepare, Progress, Result, Selection, Stop,
    ggml::{Ggml, native_string, open_dll, select_device},
    native_path, options,
};
use std::{
    any::Any,
    ffi::{CString, c_void},
    path::{Path, PathBuf},
    ptr::{self, NonNull},
    rc::Rc,
    sync::{OnceLock, RwLock},
};

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    unsafe_op_in_unsafe_fn
)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/whisper.rs"));
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
// Model load rewrites GGML timers; state initialization writes its logger.
// Neither native write may race with another Whisper call.
static NATIVE: RwLock<()> = RwLock::new(());

struct Runtime {
    api: raw::Api,
    ggml: Ggml,
    directory: PathBuf,
}

pub const SAMPLE_RATE: u32 = raw::WHISPER_SAMPLE_RATE;

const OPERATIONS: &[Operation] = &[Operation {
    name: "full",
    input: "Input { samples: mono f32 PCM at 16000 Hz, params: FullOptions }",
    output: "Output { language_id, Segment[UTF-8 text, native 10 ms ticks, token data, speaker-turn flag] }",
    parameters: "FullOptions; translation and language detection depend on the loaded vocabulary",
    progress: Progress::Percent,
    stop: Stop::NativeStageBoundary,
    delivery: Delivery::NativeCallback,
}];

static DESCRIPTION: Description = Description {
    id: "whisper.cpp",
    upstream: "v1.9.6",
    artifact: "whisper.cpp model file or native model bytes",
    artifact_kinds: &[ArtifactKind::File, ArtifactKind::Bytes],
    load_options: "ModelOptions { flash_attn }; optional explicit GGML CPU, GPU or iGPU selector",
    prepare_options: "()",
    placement: "One GPU (native GPU ordinal, with native CPU fallback) or CPU. Empty selection keeps the native default.",
    placement_stage: Placement::ModelLoad,
    device_selection: Selection::NativeDefaultOrOne,
    stages: "Model weights load without state; prepare obtains whisper_state, which retains the weight handle.",
    precision: "Storage type is model-defined; flash_attn selects the native attention implementation.",
    sharding: "Unsupported; one GPU selection and native CPU operations.",
    offload_splits: &[],
    offload_may_fallback_to_host: true,
    load_progress: Progress::Unsupported,
    load_stop: Stop::Unsupported,
    operations: OPERATIONS,
};

pub struct Whisper(&'static Runtime, crate::windows_gpu::Facts);

impl Whisper {
    /// # Safety
    /// The directory must hold the trusted ABI-matched DLLs from the pinned build.
    pub unsafe fn open(directory: &Path) -> Result<Self> {
        let directory = directory.canonicalize()?;
        let _guard = NATIVE.write().unwrap();
        if let Some(runtime) = RUNTIME.get() {
            if runtime.directory != directory {
                return Err(Error::Invalid(
                    "whisper.cpp runtime already uses another binary directory",
                ));
            }
            return Ok(Self(runtime, Default::default()));
        }
        let library = open_dll(&directory, "atelier-whisper-whisper.dll")?;
        let api = unsafe { raw::Api::from_library(library) }
            .map_err(|err| Error::native("whisper.cpp C ABI", None, err.to_string()))?;
        unsafe { api.whisper_log_set(Some(native_log_callback), std::ptr::null_mut()) };
        let ggml = Ggml::open(&directory, "whisper")?;
        Ok(Self(
            RUNTIME.get_or_init(|| Runtime {
                api,
                ggml,
                directory,
            }),
            Default::default(),
        ))
    }
}

#[derive(Default)]
pub struct ModelOptions {
    pub flash_attn: Option<bool>,
}

impl Backend for Whisper {
    fn description(&self) -> &'static Description {
        &DESCRIPTION
    }

    fn devices(&self) -> Result<Inventory> {
        let _guard = NATIVE.read().unwrap();
        self.0.ggml.devices(&self.1)
    }

    fn load(&self, request: Load<'_>, control: Control<'_>) -> Result<Box<dyn Loaded>> {
        control.before_call(
            DESCRIPTION.load_stop,
            DESCRIPTION.load_progress,
            Delivery::Single,
        )?;
        let opts = options::<ModelOptions>(request.options, "expected whisper::ModelOptions")?;
        let _guard = NATIVE.write().unwrap();
        let api = &self.0.api;
        let mut params = unsafe { api.whisper_context_default_params() };
        params.flash_attn = opts.flash_attn.unwrap_or(params.flash_attn);
        match request.devices {
            [] => {}
            [id] => {
                let devices = self.0.ggml.raw_devices()?;
                let (selected, kind) = select_device(&devices, id)?;
                match kind {
                    DeviceKind::Cpu => params.use_gpu = false,
                    DeviceKind::Gpu | DeviceKind::IntegratedGpu => {
                        let ordinal = devices
                            .iter()
                            .filter(|(_, kind)| {
                                matches!(kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)
                            })
                            .position(|(device, _)| *device == selected)
                            .unwrap();
                        params.use_gpu = true;
                        params.gpu_device = ordinal as i32;
                    }
                    _ => {
                        return Err(Error::Unsupported(
                            "whisper.cpp explicit selection is CPU, GPU or iGPU",
                        ));
                    }
                }
            }
            _ => {
                return Err(Error::Unsupported(
                    "whisper.cpp does not shard across devices",
                ));
            }
        }
        let pointer = match request.artifact {
            Artifact::File(path) => unsafe {
                api.whisper_init_from_file_with_params_no_state(native_path(path)?.as_ptr(), params)
            },
            Artifact::Bytes(bytes) => {
                // The native signature takes void*, but the pinned byte loader
                // only reads the supplied bytes synchronously into model storage.
                unsafe {
                    api.whisper_init_from_buffer_with_params_no_state(
                        bytes.as_ptr().cast_mut().cast(),
                        bytes.len(),
                        params,
                    )
                }
            }
            _ => {
                return Err(Error::Unsupported(
                    "whisper.cpp requires one model file or a byte buffer",
                ));
            }
        };
        let pointer = NonNull::new(pointer)
            .ok_or_else(|| Error::native("whisper_init_*_no_state", None, "no model returned"))?;
        let multilingual = unsafe { api.whisper_is_multilingual(pointer.as_ptr()) } != 0;
        Ok(Box::new(Rc::new(Model {
            runtime: self.0,
            pointer,
            multilingual,
        })))
    }
}

struct Model {
    runtime: &'static Runtime,
    pointer: NonNull<raw::whisper_context>,
    multilingual: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelFacts {
    pub multilingual: bool,
    pub ftype: i32,
}

impl Drop for Model {
    fn drop(&mut self) {
        let _guard = NATIVE.read().unwrap();
        unsafe { self.runtime.api.whisper_free(self.pointer.as_ptr()) };
    }
}

impl Loaded for Rc<Model> {
    fn facts(&self) -> Result<LoadedFacts> {
        let _guard = NATIVE.read().unwrap();
        let ftype = unsafe { self.runtime.api.whisper_model_ftype(self.pointer.as_ptr()) };
        let facts = ModelFacts {
            multilingual: self.multilingual,
            ftype,
        };
        Ok(LoadedFacts {
            operations: OPERATIONS.to_vec(),
            native: Some(Box::new(facts)),
            ..LoadedFacts::default()
        })
    }

    fn prepare(&self, request: Prepare<'_>) -> Result<Box<dyn Execution>> {
        if !request.devices.is_empty() {
            return Err(Error::Unsupported(
                "whisper.cpp placement is set at model load",
            ));
        }
        options::<()>(request.options, "expected () for whisper.cpp state")?;
        let _guard = NATIVE.write().unwrap();
        let pointer =
            NonNull::new(unsafe { self.runtime.api.whisper_init_state(self.pointer.as_ptr()) })
                .ok_or_else(|| {
                    Error::native("whisper_init_state", None, "no decoder state returned")
                })?;
        Ok(Box::new(State {
            model: self.clone(),
            pointer,
        }))
    }
}

struct State {
    model: Rc<Model>,
    pointer: NonNull<raw::whisper_state>,
}

impl Drop for State {
    fn drop(&mut self) {
        let _guard = NATIVE.read().unwrap();
        unsafe {
            self.model
                .runtime
                .api
                .whisper_free_state(self.pointer.as_ptr())
        };
    }
}

#[derive(Clone, Default)]
pub enum Sampling {
    #[default]
    Greedy,
    GreedyBestOf(i32),
    BeamSearch {
        beam_size: Option<i32>,
    },
}

#[derive(Clone, Default)]
pub struct FullOptions {
    pub sampling: Sampling,
    pub n_threads: Option<i32>,
    pub n_max_text_ctx: Option<i32>,
    pub offset_ms: Option<i32>,
    pub duration_ms: Option<i32>,
    pub translate: bool,
    pub no_context: Option<bool>,
    pub no_timestamps: Option<bool>,
    pub single_segment: Option<bool>,
    pub token_timestamps: Option<bool>,
    pub thold_pt: Option<f32>,
    pub thold_ptsum: Option<f32>,
    pub max_len: Option<i32>,
    pub split_on_word: Option<bool>,
    pub max_tokens: Option<i32>,
    pub audio_ctx: Option<i32>,
    pub tdrz_enable: Option<bool>,
    pub initial_prompt: Option<String>,
    pub prompt_tokens: Vec<i32>,
    pub language: Option<String>,
    pub detect_language: bool,
    pub suppress_blank: Option<bool>,
    pub suppress_nst: Option<bool>,
    pub temperature: Option<f32>,
    pub max_initial_ts: Option<f32>,
    pub length_penalty: Option<f32>,
    pub temperature_inc: Option<f32>,
    pub entropy_thold: Option<f32>,
    pub logprob_thold: Option<f32>,
    pub no_speech_thold: Option<f32>,
}

pub struct Input {
    pub samples: Vec<f32>,
    pub params: FullOptions,
}

#[derive(Debug)]
pub struct Token {
    pub id: i32,
    pub tid: i32,
    pub p: f32,
    pub plog: f32,
    pub pt: f32,
    pub ptsum: f32,
    pub t0: i64,
    pub t1: i64,
    pub t_dtw: i64,
    pub vlen: f32,
}

#[derive(Debug)]
pub struct Segment {
    pub text: String,
    /// Native timestamp ticks (10 ms).
    pub t0: i64,
    pub t1: i64,
    pub speaker_turn_next: bool,
    pub tokens: Vec<Token>,
}

#[derive(Debug)]
pub struct Output {
    pub segments: Vec<Segment>,
    pub language_id: i32,
}

struct RunCallback<'a> {
    callback: Callback<'a>,
    api: &'static raw::Api,
}

impl Execution for State {
    fn operation(&self, input: &dyn Any) -> Result<&'static str> {
        options::<Input>(input, "expected whisper::Input")?;
        Ok("full")
    }

    fn execute(&mut self, input: &dyn Any, control: Control<'_>) -> Result<NativeOutput> {
        let input = options::<Input>(input, "expected whisper::Input")?;
        let full = &OPERATIONS[0];
        control.before_call(full.stop, full.progress, full.delivery)?;
        let count = i32::try_from(input.samples.len())
            .map_err(|_| Error::Invalid("Whisper PCM sample count"))?;
        if count == 0 {
            return Err(Error::Invalid("Whisper requires nonempty 16 kHz mono PCM"));
        }
        let opts = &input.params;
        // The native mel loop uses offset_ms as an array offset and allocates
        // n_threads - 1 workers before starting the call.
        if opts.offset_ms.is_some_and(|offset| offset < 0)
            || opts.n_threads.is_some_and(|threads| threads < 1)
        {
            return Err(Error::Invalid(
                "Whisper requires nonnegative offset_ms and positive n_threads",
            ));
        }
        if !self.model.multilingual
            && (opts.translate
                || opts.detect_language
                || opts
                    .language
                    .as_deref()
                    .is_some_and(|language| !matches!(language, "en" | "english")))
        {
            return Err(Error::Unsupported(
                "English-only Whisper model cannot translate or select/detect another language",
            ));
        }
        let _guard = NATIVE.read().unwrap();
        let api = &self.model.runtime.api;
        let context = self.model.pointer.as_ptr();
        let strategy = match opts.sampling {
            Sampling::Greedy | Sampling::GreedyBestOf(_) => {
                raw::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY
            }
            Sampling::BeamSearch { .. } => {
                raw::whisper_sampling_strategy_WHISPER_SAMPLING_BEAM_SEARCH
            }
        };
        let mut params = unsafe { api.whisper_full_default_params(strategy) };
        match opts.sampling {
            Sampling::GreedyBestOf(best_of) => params.greedy.best_of = best_of,
            Sampling::BeamSearch {
                beam_size: Some(beam_size),
            } => params.beam_search.beam_size = beam_size,
            _ => {}
        }
        params.n_threads = opts.n_threads.unwrap_or(params.n_threads);
        params.n_max_text_ctx = opts.n_max_text_ctx.unwrap_or(params.n_max_text_ctx);
        params.offset_ms = opts.offset_ms.unwrap_or(params.offset_ms);
        params.duration_ms = opts.duration_ms.unwrap_or(params.duration_ms);
        params.translate = opts.translate;
        params.no_context = opts.no_context.unwrap_or(params.no_context);
        params.no_timestamps = opts.no_timestamps.unwrap_or(params.no_timestamps);
        params.single_segment = opts.single_segment.unwrap_or(params.single_segment);
        params.token_timestamps = opts.token_timestamps.unwrap_or(params.token_timestamps);
        params.thold_pt = opts.thold_pt.unwrap_or(params.thold_pt);
        params.thold_ptsum = opts.thold_ptsum.unwrap_or(params.thold_ptsum);
        params.max_len = opts.max_len.unwrap_or(params.max_len);
        params.split_on_word = opts.split_on_word.unwrap_or(params.split_on_word);
        params.max_tokens = opts.max_tokens.unwrap_or(params.max_tokens);
        params.audio_ctx = opts.audio_ctx.unwrap_or(params.audio_ctx);
        params.tdrz_enable = opts.tdrz_enable.unwrap_or(params.tdrz_enable);
        params.detect_language = opts.detect_language;
        params.suppress_blank = opts.suppress_blank.unwrap_or(params.suppress_blank);
        params.suppress_nst = opts.suppress_nst.unwrap_or(params.suppress_nst);
        params.temperature = opts.temperature.unwrap_or(params.temperature);
        params.max_initial_ts = opts.max_initial_ts.unwrap_or(params.max_initial_ts);
        params.length_penalty = opts.length_penalty.unwrap_or(params.length_penalty);
        params.temperature_inc = opts.temperature_inc.unwrap_or(params.temperature_inc);
        params.entropy_thold = opts.entropy_thold.unwrap_or(params.entropy_thold);
        params.logprob_thold = opts.logprob_thold.unwrap_or(params.logprob_thold);
        params.no_speech_thold = opts.no_speech_thold.unwrap_or(params.no_speech_thold);
        params.print_progress = false;
        params.print_realtime = false;
        let language = opts
            .language
            .as_deref()
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::Invalid("NUL in Whisper language"))?;
        let prompt = opts
            .initial_prompt
            .as_deref()
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::Invalid("NUL in Whisper prompt"))?;
        if let Some(language) = &language {
            params.language = language.as_ptr();
        }
        if let Some(prompt) = &prompt {
            params.initial_prompt = prompt.as_ptr();
        }
        if !opts.prompt_tokens.is_empty() {
            let vocab_size = unsafe { api.whisper_n_vocab(context) };
            if opts
                .prompt_tokens
                .iter()
                .any(|&token| token < 0 || token >= vocab_size)
            {
                return Err(Error::Invalid("Whisper prompt token outside vocabulary"));
            }
            params.prompt_tokens = opts.prompt_tokens.as_ptr();
            params.prompt_n_tokens = i32::try_from(opts.prompt_tokens.len())
                .map_err(|_| Error::Invalid("Whisper prompt token count"))?;
        }
        let callback = RunCallback {
            callback: Callback::new(control),
            api,
        };
        let userdata = ptr::from_ref(&callback).cast_mut().cast();
        if callback.callback.control.observer.is_some() {
            params.progress_callback = Some(run_progress);
            params.progress_callback_user_data = userdata;
            params.new_segment_callback = Some(new_segment);
            params.new_segment_callback_user_data = userdata;
        }
        params.abort_callback = Some(run_abort);
        params.abort_callback_user_data = userdata;
        params.encoder_begin_callback = Some(encoder_begin);
        params.encoder_begin_callback_user_data = userdata;
        let state = self.pointer.as_ptr();
        // whisper_full_with_state joins native work before returning. Native
        // callbacks borrow per-call options and never own Rust state.
        let code = unsafe {
            api.whisper_full_with_state(context, state, params, input.samples.as_ptr(), count)
        };
        callback.callback.finish()?;
        if code != 0 {
            return Err(Error::native(
                "whisper_full_with_state",
                i64::from(code),
                "transcription failed",
            ));
        }
        Ok(Box::new(Output {
            segments: (0..unsafe { api.whisper_full_n_segments_from_state(state) })
                .map(|i| unsafe { segment(api, state, i) })
                .collect(),
            language_id: unsafe { api.whisper_full_lang_id_from_state(state) },
        }))
    }
}

unsafe fn segment(api: &raw::Api, state: *mut raw::whisper_state, i: i32) -> Segment {
    unsafe {
        Segment {
            text: native_string(api.whisper_full_get_segment_text_from_state(state, i)),
            t0: api.whisper_full_get_segment_t0_from_state(state, i),
            t1: api.whisper_full_get_segment_t1_from_state(state, i),
            speaker_turn_next: api.whisper_full_get_segment_speaker_turn_next_from_state(state, i),
            tokens: (0..api.whisper_full_n_tokens_from_state(state, i))
                .map(|j| {
                    let t = api.whisper_full_get_token_data_from_state(state, i, j);
                    Token {
                        id: t.id,
                        tid: t.tid,
                        p: t.p,
                        plog: t.plog,
                        pt: t.pt,
                        ptsum: t.ptsum,
                        t0: t.t0,
                        t1: t.t1,
                        t_dtw: t.t_dtw,
                        vlen: t.vlen,
                    }
                })
                .collect(),
        }
    }
}

unsafe extern "C" fn run_progress(
    _: *mut raw::whisper_context,
    _: *mut raw::whisper_state,
    percent: i32,
    data: *mut c_void,
) {
    unsafe { &*data.cast::<RunCallback<'_>>() }
        .callback
        .emit(Event::RunPercent(percent));
}

unsafe extern "C" fn new_segment(
    _: *mut raw::whisper_context,
    state: *mut raw::whisper_state,
    count: i32,
    data: *mut c_void,
) {
    let callback = unsafe { &*data.cast::<RunCallback<'_>>() };
    let total = unsafe { callback.api.whisper_full_n_segments_from_state(state) };
    for i in total - count..total {
        let segment = unsafe { segment(callback.api, state, i) };
        callback.callback.emit(Event::Output(&segment));
    }
}

unsafe extern "C" fn run_abort(data: *mut c_void) -> bool {
    unsafe { &*data.cast::<RunCallback<'_>>() }.callback.abort()
}

unsafe extern "C" fn encoder_begin(
    _: *mut raw::whisper_context,
    _: *mut raw::whisper_state,
    data: *mut c_void,
) -> bool {
    !unsafe { run_abort(data) }
}

unsafe extern "C" fn native_log_callback(
    level: raw::ggml_log_level,
    text: *const std::ffi::c_char,
    _: *mut std::ffi::c_void,
) {
    unsafe { crate::native_log::callback("whisper.cpp", level, text) };
}
