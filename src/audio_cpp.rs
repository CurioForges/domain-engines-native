//! The pinned audio.cpp C ABI. Model packages, requests and sessions are native.
mod output;

pub use output::{
    Audio, NativeResult, OutputArtifact, ResultView, Segment, SpeakerTurn, StreamAudio,
    StreamEvent, VoiceActivity,
};

use crate::{
    Artifact, ArtifactKind, Backend, Callback, Control, Delivery, Description, DeviceUse, Error,
    Event, Execution, Inventory, Load, Loaded, LoadedFacts, NativeOutput, Operation, Placement,
    Prepare, Progress, Result, Selection, Stop,
    ggml::{Ggml, native_string, open_dll},
    native_path, options,
};
use std::{
    any::Any,
    collections::BTreeMap,
    ffi::{CString, c_char},
    path::{Path, PathBuf},
    ptr::{NonNull, null, null_mut},
    sync::{Mutex, OnceLock},
};

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    clippy::too_many_arguments,
    unsafe_op_in_unsafe_fn
)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/audio-cpp.rs"));
}

const OK: raw::audiocpp_status = raw::audiocpp_status_AUDIOCPP_OK;
const NOT_AVAILABLE: raw::audiocpp_status = raw::audiocpp_status_AUDIOCPP_ERR_NOT_AVAILABLE;

const fn operation(
    name: &'static str,
    input: &'static str,
    output: &'static str,
    delivery: Delivery,
) -> Operation {
    Operation {
        name,
        input,
        output,
        parameters: "Native model task, mode and declared option maps",
        progress: Progress::Unsupported,
        stop: Stop::Unsupported,
        delivery,
    }
}

const BACKEND: Operation = operation(
    "session-backend",
    "Input::SessionBackend",
    "SessionBackend",
    Delivery::Single,
);
const RUN: Operation = operation("run", "Input::Run", "NativeResult", Delivery::Single);
const POLICY: Operation = operation(
    "stream-policy",
    "Input::StreamPolicy",
    "StreamPolicy",
    Delivery::CallerStepped,
);
const START: Operation = operation(
    "stream-start",
    "Input::Start",
    "(), optional synchronous StreamAudio events",
    Delivery::NativeCallback,
);
const PUSH: Operation = operation(
    "stream-push",
    "Input::Push",
    "Option<StreamEvent>",
    Delivery::CallerStepped,
);
const NEXT: Operation = operation(
    "stream-next-event",
    "Input::NextEvent",
    "Option<StreamEvent>",
    Delivery::CallerStepped,
);
const FINISH: Operation = operation(
    "stream-finish",
    "Input::Finish",
    "NativeResult",
    Delivery::CallerStepped,
);
const RESET: Operation = operation(
    "stream-reset",
    "Input::Reset",
    "()",
    Delivery::CallerStepped,
);
const STREAM: &[Operation] = &[POLICY, START, PUSH, NEXT, FINISH, RESET];

static DESCRIPTION: Description = Description {
    id: "audio.cpp",
    upstream: "v0.9.9",
    artifact: "Native model file (such as GGUF) or model package directory",
    artifact_kinds: &[ArtifactKind::File, ArtifactKind::Directory],
    load_options: "LoadOptions: native family/config/weight selectors, model-spec override and load options",
    prepare_options: "SessionOptions: native task, mode, threads and session options",
    placement: "Default CPU or one GGML registry device at session creation; auxiliary stages are model-dependent",
    placement_stage: Placement::Prepare,
    device_selection: Selection::NativeDefaultOrOne,
    stages: "Model load, task session creation, and native request-dependent allocation during run or stream start",
    precision: "Model storage and native per-family options",
    sharding: "The v0.9.9 C ABI accepts one primary backend and device per session",
    offload_splits: &[],
    offload_may_fallback_to_host: true,
    load_progress: Progress::Unsupported,
    load_stop: Stop::Unsupported,
    operations: &[BACKEND, RUN, POLICY, START, PUSH, NEXT, FINISH, RESET],
};

struct Runtime {
    api: raw::Api,
    ggml: Ggml,
    directory: PathBuf,
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
static OPEN: Mutex<()> = Mutex::new(());

pub struct AudioCpp {
    runtime: &'static Runtime,
    registry: NonNull<raw::audiocpp_registry>,
    windows: crate::windows_gpu::Facts,
}

impl AudioCpp {
    /// Open a registry using the official library and its bundled GGML plugins.
    ///
    /// # Safety
    /// `directory` must contain the trusted, matching v0.9.9 `libs` bundle.
    /// Windows resolves the bundle's GGML imports process-wide by DLL name.
    pub unsafe fn open(directory: &Path) -> Result<Self> {
        let directory = directory.canonicalize()?;
        let _opening = OPEN.lock().unwrap();
        let runtime = match RUNTIME.get() {
            Some(runtime) if runtime.directory == directory => runtime,
            Some(_) => {
                return Err(Error::Invalid(
                    "audio.cpp already uses another library directory",
                ));
            }
            None => {
                let library = open_dll(&directory, "audiocpp.dll")?;
                let api = unsafe { raw::Api::from_library(library) }
                    .map_err(|error| Error::native("audio.cpp C ABI", None, error.to_string()))?;
                let version = unsafe { api.audiocpp_abi_version() };
                if version >> 16 != raw::AUDIOCPP_ABI_VERSION_MAJOR
                    || (version >> 8) & 0xff < raw::AUDIOCPP_ABI_VERSION_MINOR
                {
                    return Err(Error::native(
                        "audiocpp_abi_version",
                        i64::from(version),
                        "incompatible C ABI",
                    ));
                }
                unsafe { api.audiocpp_log_set(Some(native_log_callback), std::ptr::null_mut()) };
                let ggml = Ggml::open_with_stem(&directory, "ggml")?;
                RUNTIME.get_or_init(|| Runtime {
                    api,
                    ggml,
                    directory,
                })
            }
        };
        let mut registry = null_mut();
        let status = unsafe { runtime.api.audiocpp_registry_create(null(), &mut registry) };
        check(&runtime.api, "audiocpp_registry_create", status)?;
        Ok(Self {
            runtime,
            registry: handle("audiocpp_registry_create", registry)?,
            windows: Default::default(),
        })
    }

    pub fn version(&self) -> (String, u32) {
        let api = &self.runtime.api;
        unsafe {
            (
                native_string(api.audiocpp_build_version()),
                api.audiocpp_abi_version(),
            )
        }
    }

    pub fn families(&self) -> Result<Vec<String>> {
        let api = &self.runtime.api;
        let registry = self.registry.as_ptr();
        read_strings(
            api,
            "audiocpp_registry_family",
            unsafe { api.audiocpp_registry_family_count(registry) },
            |index, value| unsafe { api.audiocpp_registry_family(registry, index, value) },
        )
    }

    pub fn request(&self) -> Result<Request> {
        Request::new()
    }
}

impl Drop for AudioCpp {
    fn drop(&mut self) {
        unsafe {
            self.runtime
                .api
                .audiocpp_registry_free(self.registry.as_ptr())
        };
    }
}

#[derive(Default, serde::Serialize)]
pub struct LoadOptions {
    pub family_hint: Option<String>,
    pub config_id: Option<String>,
    pub weight_id: Option<String>,
    pub model_spec_override: Option<PathBuf>,
    pub options: BTreeMap<String, String>,
}

impl Backend for AudioCpp {
    fn description(&self) -> &'static Description {
        &DESCRIPTION
    }

    fn devices(&self) -> Result<Inventory> {
        let mut inventory = self.runtime.ggml.devices(&self.windows)?;
        for device in &mut inventory.devices {
            if backend_name(&device.driver).is_none() {
                device.selection = DeviceUse::ReportedOnly;
            }
        }
        Ok(inventory)
    }

    fn process_gpu_bytes(&self, physical_id: &str) -> Option<u64> {
        self.windows.process_bytes(physical_id)
    }

    fn load(&self, request: Load<'_>, control: Control<'_>) -> Result<Box<dyn Loaded>> {
        control.before_call(Stop::Unsupported, Progress::Unsupported, Delivery::Single)?;
        if !request.devices.is_empty() {
            return Err(Error::Unsupported(
                "audio.cpp selects the device at session creation",
            ));
        }
        let path = match request.artifact {
            Artifact::File(path) | Artifact::Directory(path) => native_path(path)?,
            _ => {
                return Err(Error::Unsupported(
                    "audio.cpp requires a model file or directory",
                ));
            }
        };
        let opts = options::<LoadOptions>(request.options, "expected audio_cpp::LoadOptions")?;
        let family = opts.family_hint.as_deref().map(c_string).transpose()?;
        let config_id = opts.config_id.as_deref().map(c_string).transpose()?;
        let weight_id = opts.weight_id.as_deref().map(c_string).transpose()?;
        let spec = opts
            .model_spec_override
            .as_deref()
            .map(native_path)
            .transpose()?;
        let config = raw::audiocpp_model_config {
            family_hint: c_ptr(family.as_ref()),
            config_id: c_ptr(config_id.as_ref()),
            weight_id: c_ptr(weight_id.as_ref()),
            model_spec_override: c_ptr(spec.as_ref()),
        };
        let api = &self.runtime.api;
        let native_options = Options::new(api, &opts.options)?;
        let mut model = null_mut();
        let status = unsafe {
            api.audiocpp_model_load(
                self.registry.as_ptr(),
                path.as_ptr(),
                &config,
                native_options.ptr(),
                &mut model,
            )
        };
        check(api, "audiocpp_model_load", status)?;
        Ok(Box::new(Model {
            runtime: self.runtime,
            raw: handle("audiocpp_model_load", model)?,
        }))
    }
}

struct Model {
    runtime: &'static Runtime,
    raw: NonNull<raw::audiocpp_model>,
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { self.runtime.api.audiocpp_model_free(self.raw.as_ptr()) };
    }
}

#[derive(Debug)]
pub struct Task {
    pub name: String,
    pub offline: bool,
    pub streaming: bool,
}

#[derive(Debug)]
pub struct OptionInfo {
    pub name: String,
    pub value_name: String,
    pub description: String,
    pub default_value: String,
    pub minimum: String,
    pub maximum: String,
    pub required: bool,
}

#[derive(Debug)]
pub struct ModelFacts {
    pub family: String,
    pub description: String,
    pub tasks: Vec<Task>,
    pub languages: Vec<String>,
    pub supports_timestamps: bool,
    pub supports_speaker_reference: bool,
    pub supports_style_condition: bool,
    pub load_options: Vec<OptionInfo>,
    pub session_options: Vec<OptionInfo>,
    pub request_options: Vec<OptionInfo>,
}

impl Model {
    fn option_info(&self, scope: raw::audiocpp_option_scope) -> Result<Vec<OptionInfo>> {
        let api = &self.runtime.api;
        let model = self.raw.as_ptr();
        (0..unsafe { api.audiocpp_model_option_count(model, scope) })
            .map(|index| {
                let [
                    mut name,
                    mut value,
                    mut description,
                    mut default_value,
                    mut min,
                    mut max,
                ] = [null(); 6];
                let mut required = 0;
                let status = unsafe {
                    api.audiocpp_model_option(
                        model,
                        scope,
                        index,
                        &mut name,
                        &mut value,
                        &mut description,
                        &mut default_value,
                        &mut min,
                        &mut max,
                        &mut required,
                    )
                };
                check(api, "audiocpp_model_option", status)?;
                Ok(unsafe {
                    OptionInfo {
                        name: native_string(name),
                        value_name: native_string(value),
                        description: native_string(description),
                        default_value: native_string(default_value),
                        minimum: native_string(min),
                        maximum: native_string(max),
                        required: required != 0,
                    }
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, serde::Serialize)]
pub enum Mode {
    Offline,
    Streaming,
}

#[derive(serde::Serialize)]
pub struct SessionOptions {
    pub task: String,
    pub mode: Mode,
    pub threads: i32,
    pub options: BTreeMap<String, String>,
}

impl Loaded for Model {
    fn facts(&self) -> Result<LoadedFacts> {
        let api = &self.runtime.api;
        let model = self.raw.as_ptr();
        let tasks: Vec<_> = (0..unsafe { api.audiocpp_task_count() })
            .filter_map(|index| unsafe {
                let name = api.audiocpp_task_name(index);
                let offline = api.audiocpp_model_supports(model, name, c"offline".as_ptr()) != 0;
                let streaming =
                    api.audiocpp_model_supports(model, name, c"streaming".as_ptr()) != 0;
                (offline || streaming).then(|| Task {
                    name: native_string(name),
                    offline,
                    streaming,
                })
            })
            .collect();
        let mut operations = vec![BACKEND];
        if tasks.iter().any(|task| task.offline) {
            operations.push(RUN);
        }
        if tasks.iter().any(|task| task.streaming) {
            operations.extend_from_slice(STREAM);
        }
        let languages = read_strings(
            api,
            "audiocpp_model_language",
            unsafe { api.audiocpp_model_language_count(model) },
            |index, value| unsafe { api.audiocpp_model_language(model, index, value) },
        )?;
        let facts = ModelFacts {
            family: unsafe { native_string(api.audiocpp_model_family(model)) },
            description: unsafe { native_string(api.audiocpp_model_description(model)) },
            tasks,
            languages,
            supports_timestamps: unsafe { api.audiocpp_model_supports_timestamps(model) != 0 },
            supports_speaker_reference: unsafe {
                api.audiocpp_model_supports_speaker_reference(model) != 0
            },
            supports_style_condition: unsafe {
                api.audiocpp_model_supports_style_condition(model) != 0
            },
            load_options: self
                .option_info(raw::audiocpp_option_scope_AUDIOCPP_OPTION_SCOPE_LOAD)?,
            session_options: self
                .option_info(raw::audiocpp_option_scope_AUDIOCPP_OPTION_SCOPE_SESSION)?,
            request_options: self
                .option_info(raw::audiocpp_option_scope_AUDIOCPP_OPTION_SCOPE_REQUEST)?,
        };
        Ok(LoadedFacts {
            operations,
            native: Some(Box::new(facts)),
            ..LoadedFacts::default()
        })
    }

    fn prepare(&self, request: Prepare<'_>) -> Result<Box<dyn Execution>> {
        let opts =
            options::<SessionOptions>(request.options, "expected audio_cpp::SessionOptions")?;
        let (backend, device) = match request.devices {
            [] => (c"cpu", 0),
            [id] => {
                let (driver, ordinal) = self.runtime.ggml.registry_device(id)?;
                (
                    backend_name(&driver).ok_or(Error::Unsupported("audio.cpp device selector"))?,
                    ordinal,
                )
            }
            _ => return Err(Error::Unsupported("audio.cpp selects one primary device")),
        };
        let config = raw::audiocpp_backend_config {
            backend: backend.as_ptr(),
            device,
            threads: opts.threads,
        };
        let task = c_string(&opts.task)?;
        let mode = match opts.mode {
            Mode::Offline => c"offline",
            Mode::Streaming => c"streaming",
        };
        let api = &self.runtime.api;
        let native_options = Options::new(api, &opts.options)?;
        let mut session = null_mut();
        let status = unsafe {
            api.audiocpp_session_create(
                self.raw.as_ptr(),
                task.as_ptr(),
                mode.as_ptr(),
                &config,
                native_options.ptr(),
                &mut session,
            )
        };
        check(api, "audiocpp_session_create", status)?;
        Ok(Box::new(Session {
            api,
            raw: handle("audiocpp_session_create", session)?,
        }))
    }
}

fn backend_name(driver: &str) -> Option<&'static std::ffi::CStr> {
    Some(match driver {
        "CPU" => c"cpu",
        "CUDA" | "MUSA" => c"cuda",
        "ROCm" => c"hip",
        "Vulkan" => c"vulkan",
        "MTL" => c"metal",
        "WebGPU" => c"webgpu",
        "SYCL" => c"sycl",
        _ => return None,
    })
}

pub struct Request {
    api: &'static raw::Api,
    raw: NonNull<raw::audiocpp_request>,
}

impl Drop for Request {
    fn drop(&mut self) {
        unsafe { self.api.audiocpp_request_free(self.raw.as_ptr()) };
    }
}

impl Request {
    /// Create a native request after the process has opened audio.cpp.
    pub fn new() -> Result<Self> {
        let api = &RUNTIME
            .get()
            .ok_or(Error::Invalid("audio.cpp runtime has not been opened"))?
            .api;
        let raw = handle("audiocpp_request_create", unsafe {
            api.audiocpp_request_create()
        })?;
        Ok(Self { api, raw })
    }

    pub fn set_text(&mut self, text: &str, language: Option<&str>) -> Result<()> {
        let text = c_string(text)?;
        let language = language.map(c_string).transpose()?;
        check(self.api, "audiocpp_request_set_text", unsafe {
            self.api.audiocpp_request_set_text(
                self.raw.as_ptr(),
                text.as_ptr(),
                c_ptr(language.as_ref()),
            )
        })
    }

    pub fn set_audio(&mut self, audio: Audio<'_>) -> Result<()> {
        let frames = audio.frames()?;
        check(self.api, "audiocpp_request_set_audio", unsafe {
            self.api.audiocpp_request_set_audio(
                self.raw.as_ptr(),
                audio.samples.as_ptr(),
                frames,
                audio.sample_rate,
                audio.channels,
            )
        })
    }

    pub fn set_voice_audio(&mut self, audio: Audio<'_>) -> Result<()> {
        let frames = audio.frames()?;
        check(self.api, "audiocpp_request_set_voice_audio", unsafe {
            self.api.audiocpp_request_set_voice_audio(
                self.raw.as_ptr(),
                audio.samples.as_ptr(),
                frames,
                audio.sample_rate,
                audio.channels,
            )
        })
    }

    pub fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        let key = c_string(key)?;
        let value = c_string(value)?;
        check(self.api, "audiocpp_request_set_option", unsafe {
            self.api
                .audiocpp_request_set_option(self.raw.as_ptr(), key.as_ptr(), value.as_ptr())
        })
    }
}

pub enum Input {
    SessionBackend,
    Run(Request),
    StreamPolicy,
    Start(Option<Request>),
    Push {
        samples: Vec<f32>,
        sample_rate: i32,
        channels: i32,
        start_sample: i64,
    },
    NextEvent,
    Finish,
    Reset,
}

impl Input {
    fn operation(&self) -> Operation {
        match self {
            Self::SessionBackend => BACKEND,
            Self::Run(_) => RUN,
            Self::StreamPolicy => POLICY,
            Self::Start(_) => START,
            Self::Push { .. } => PUSH,
            Self::NextEvent => NEXT,
            Self::Finish => FINISH,
            Self::Reset => RESET,
        }
    }
}

#[derive(Debug)]
pub struct SessionBackend {
    pub backend: String,
    pub device: i32,
    pub device_name: String,
    pub device_description: String,
}

#[derive(Debug)]
pub struct StreamPolicy {
    pub input_kind: i32,
    pub output_kind: i32,
    pub preferred_chunk_samples: i64,
    pub preferred_chunk_seconds: f64,
}

struct Session {
    api: &'static raw::Api,
    raw: NonNull<raw::audiocpp_session>,
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { self.api.audiocpp_session_free(self.raw.as_ptr()) };
    }
}

impl Execution for Session {
    fn operation(&self, input: &dyn Any) -> Result<&'static str> {
        Ok(options::<Input>(input, "expected audio_cpp::Input")?
            .operation()
            .name)
    }

    fn execute(&mut self, input: &dyn Any, control: Control<'_>) -> Result<NativeOutput> {
        let input = options::<Input>(input, "expected audio_cpp::Input")?;
        let op = input.operation();
        control.before_call(op.stop, op.progress, op.delivery)?;
        let api = self.api;
        let session = self.raw.as_ptr();
        match input {
            Input::SessionBackend => {
                let (mut backend, mut device, mut name, mut description) =
                    (null(), 0, null(), null());
                let status = unsafe {
                    api.audiocpp_session_backend(
                        session,
                        &mut backend,
                        &mut device,
                        &mut name,
                        &mut description,
                    )
                };
                check(api, "audiocpp_session_backend", status)?;
                Ok(Box::new(unsafe {
                    SessionBackend {
                        backend: native_string(backend),
                        device,
                        device_name: native_string(name),
                        device_description: native_string(description),
                    }
                }))
            }
            Input::Run(request) => {
                let mut result = null_mut();
                let status =
                    unsafe { api.audiocpp_session_run(session, request.raw.as_ptr(), &mut result) };
                check(api, "audiocpp_session_run", status)?;
                Ok(Box::new(NativeResult::new(
                    api,
                    handle("audiocpp_session_run", result)?,
                )))
            }
            Input::StreamPolicy => {
                let (
                    mut input_kind,
                    mut output_kind,
                    mut preferred_chunk_samples,
                    mut preferred_chunk_seconds,
                ) = (0, 0, 0, 0.0);
                let status = unsafe {
                    api.audiocpp_stream_policy(
                        session,
                        &mut input_kind,
                        &mut output_kind,
                        &mut preferred_chunk_samples,
                        &mut preferred_chunk_seconds,
                    )
                };
                check(api, "audiocpp_stream_policy", status)?;
                Ok(Box::new(StreamPolicy {
                    input_kind,
                    output_kind,
                    preferred_chunk_samples,
                    preferred_chunk_seconds,
                }))
            }
            Input::Start(request) => {
                let request = request
                    .as_ref()
                    .map_or(null(), |request| request.raw.as_ptr());
                if control.observer.is_some() {
                    start_stream_observed(api, session, request, control)?;
                } else {
                    check(api, "audiocpp_stream_start", unsafe {
                        api.audiocpp_stream_start(session, request)
                    })?;
                }
                Ok(Box::new(()))
            }
            Input::Push {
                samples,
                sample_rate,
                channels,
                start_sample,
            } => {
                let frames = Audio {
                    samples,
                    sample_rate: *sample_rate,
                    channels: *channels,
                }
                .frames()?;
                let mut event = null_mut();
                let status = unsafe {
                    api.audiocpp_stream_push(
                        session,
                        samples.as_ptr(),
                        frames,
                        *sample_rate,
                        *channels,
                        *start_sample,
                        &mut event,
                    )
                };
                check(api, "audiocpp_stream_push", status)?;
                Ok(Box::new(
                    NonNull::new(event).map(|event| StreamEvent::new(api, event)),
                ))
            }
            Input::NextEvent => {
                let mut event = null_mut();
                check(api, "audiocpp_stream_next_event", unsafe {
                    api.audiocpp_stream_next_event(session, &mut event)
                })?;
                Ok(Box::new(
                    NonNull::new(event).map(|event| StreamEvent::new(api, event)),
                ))
            }
            Input::Finish => {
                let mut result = null_mut();
                check(api, "audiocpp_stream_finish", unsafe {
                    api.audiocpp_stream_finish(session, &mut result)
                })?;
                Ok(Box::new(NativeResult::new(
                    api,
                    handle("audiocpp_stream_finish", result)?,
                )))
            }
            Input::Reset => {
                check(api, "audiocpp_stream_reset", unsafe {
                    api.audiocpp_stream_reset(session)
                })?;
                Ok(Box::new(()))
            }
        }
    }
}

// The pinned C ABI calls this sink synchronously while stream_start runs.
// Never expose borrowed C event storage or retain the observer across calls.
struct StreamCallback<'a> {
    api: &'static raw::Api,
    callback: Callback<'a>,
    error: Mutex<Option<Error>>,
}

unsafe extern "C" fn stream_audio_callback(
    event: *const raw::audiocpp_event,
    data: *mut std::ffi::c_void,
) {
    let context = unsafe { &*data.cast::<StreamCallback<'_>>() };
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match unsafe { output::copy_event_audio(context.api, event) } {
            Ok(Some(audio)) => context.callback.emit(Event::Output(&audio)),
            Ok(None) => {}
            Err(error) => {
                context.error.lock().unwrap().get_or_insert(error);
            }
        }
    }));
    if caught.is_err() {
        context
            .callback
            .panicked
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn start_stream_observed(
    api: &'static raw::Api,
    session: *mut raw::audiocpp_session,
    request: *const raw::audiocpp_request,
    control: Control<'_>,
) -> Result<()> {
    let mut context = StreamCallback {
        api,
        callback: Callback::new(control),
        error: Mutex::new(None),
    };
    check(api, "audiocpp_stream_set_event_callback", unsafe {
        api.audiocpp_stream_set_event_callback(
            session,
            Some(stream_audio_callback),
            (&mut context as *mut StreamCallback<'_>).cast(),
        )
    })?;
    let result = check(api, "audiocpp_stream_start", unsafe {
        api.audiocpp_stream_start(session, request)
    });
    // Clear before the stack context expires, including the native-error path.
    check(api, "audiocpp_stream_clear_event_callback", unsafe {
        api.audiocpp_stream_set_event_callback(session, None, null_mut())
    })?;
    result?;
    context.callback.finish()?;
    if let Some(error) = context.error.into_inner().unwrap() {
        return Err(error);
    }
    Ok(())
}

struct Options<'a> {
    api: &'a raw::Api,
    raw: Option<NonNull<raw::audiocpp_options>>,
}

impl<'a> Options<'a> {
    fn new(api: &'a raw::Api, values: &BTreeMap<String, String>) -> Result<Self> {
        if values.is_empty() {
            return Ok(Self { api, raw: None });
        }
        let raw = handle("audiocpp_options_create", unsafe {
            api.audiocpp_options_create()
        })?;
        let options = Self {
            api,
            raw: Some(raw),
        };
        for (key, value) in values {
            let key = c_string(key)?;
            let value = c_string(value)?;
            check(api, "audiocpp_options_set", unsafe {
                api.audiocpp_options_set(raw.as_ptr(), key.as_ptr(), value.as_ptr())
            })?;
        }
        Ok(options)
    }

    fn ptr(&self) -> *const raw::audiocpp_options {
        self.raw.map_or(null(), |value| value.as_ptr())
    }
}

impl Drop for Options<'_> {
    fn drop(&mut self) {
        unsafe {
            self.api
                .audiocpp_options_free(self.raw.map_or(null_mut(), NonNull::as_ptr))
        };
    }
}

fn c_string(value: &str) -> Result<CString> {
    CString::new(value).map_err(|_| Error::Invalid("NUL in audio.cpp text"))
}

fn c_ptr(value: Option<&CString>) -> *const c_char {
    value.map_or(null(), |value| value.as_ptr())
}

fn read_strings(
    api: &raw::Api,
    operation: &'static str,
    count: usize,
    read: impl Fn(usize, *mut *const c_char) -> raw::audiocpp_status,
) -> Result<Vec<String>> {
    (0..count)
        .map(|index| {
            let mut value = null();
            check(api, operation, read(index, &mut value))?;
            Ok(unsafe { native_string(value) })
        })
        .collect()
}

fn check(api: &raw::Api, operation: &'static str, status: raw::audiocpp_status) -> Result<()> {
    if status == OK {
        Ok(())
    } else {
        Err(Error::native(operation, i64::from(status), unsafe {
            native_string(api.audiocpp_last_error())
        }))
    }
}

pub(crate) fn session_runtime_detail(error: &Error) -> Option<&str> {
    match error {
        Error::Native {
            operation: "audiocpp_session_create",
            code: Some(code),
            detail,
        } if *code == i64::from(raw::audiocpp_status_AUDIOCPP_ERR_RUNTIME) => Some(detail),
        _ => None,
    }
}

fn handle<T>(operation: &'static str, value: *mut T) -> Result<NonNull<T>> {
    NonNull::new(value)
        .ok_or_else(|| Error::native(operation, None, "native API returned no handle"))
}

unsafe extern "C" fn native_log_callback(
    level: raw::audiocpp_log_level,
    text: *const std::ffi::c_char,
    _: *mut std::ffi::c_void,
) {
    unsafe { crate::native_log::callback("audio.cpp", level, text) };
}
