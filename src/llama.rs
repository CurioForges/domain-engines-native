//! llama.cpp GGUF model, context, token and batch operations.
use crate::{
    Artifact, ArtifactKind, Backend, Callback, Control, Delivery, Description, DeviceKind, Error,
    Event, Execution, GpuOffload, Inventory, Load, Loaded, LoadedFacts, NativeOutput, OffloadSplit,
    Operation, Placement, Prepare, Progress, Result, Selection, Stop,
    ggml::{Ggml, open_dll, select_device},
    native_path, options,
};
use std::{
    any::Any,
    ffi::c_void,
    path::{Path, PathBuf},
    ptr::{self, NonNull},
    rc::Rc,
    sync::{OnceLock, RwLock},
};

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    unsafe_op_in_unsafe_fn,
    clippy::too_many_arguments
)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/llama.rs"));
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
// llama_model_load_* also rewrites the GGML Windows timing globals.
static NATIVE: RwLock<()> = RwLock::new(());

struct Runtime {
    api: raw::Api,
    ggml: Ggml,
    directory: PathBuf,
}

const OPERATIONS: &[Operation] = &[
    Operation {
        name: "tokenize",
        input: "Input::Tokenize (bytes, add_special, parse_special)",
        output: "Output::Tokens(Vec<llama_token>)",
        parameters: "native vocabulary flags",
        progress: Progress::Unsupported,
        stop: Stop::Unsupported,
        delivery: Delivery::Single,
    },
    Operation {
        name: "token_to_piece",
        input: "Input::TokenPiece (llama_token, lstrip, special)",
        output: "Output::Bytes (token piece, possibly partial UTF-8)",
        parameters: "native token_to_piece flags",
        progress: Progress::Unsupported,
        stop: Stop::Unsupported,
        delivery: Delivery::Single,
    },
    Operation {
        name: "encode",
        input: "Input::Batch (llama_batch fields)",
        output: "Output::Batch (requested logits or embeddings)",
        parameters: "output token indices or sequence IDs",
        progress: Progress::Unsupported,
        stop: Stop::Unsupported,
        delivery: Delivery::Single,
    },
    Operation {
        name: "decode",
        input: "Input::Batch (llama_batch fields)",
        output: "Output::Batch (requested logits or embeddings, optional sampled token and EOG flag)",
        parameters: "output indices, greedy or seeded distribution sampler",
        progress: Progress::Unsupported,
        stop: Stop::NativeCpuOnly,
        delivery: Delivery::CallerStepped,
    },
    Operation {
        name: "memory_clear",
        input: "Input::ClearMemory",
        output: "Output::Cleared",
        parameters: "data flag",
        progress: Progress::Unsupported,
        stop: Stop::Unsupported,
        delivery: Delivery::Single,
    },
];

static DESCRIPTION: Description = Description {
    id: "llama.cpp",
    upstream: "b6500",
    artifact: "GGUF file or native ordered GGUF split files",
    artifact_kinds: &[ArtifactKind::File, ArtifactKind::OrderedFileParts],
    load_options: "ModelOptions { n_gpu_layers, split_mode, main_gpu, tensor_split, use_mmap, use_mlock, check_tensors, vocab_only }",
    prepare_options: "ContextOptions { n_ctx, n_batch, n_ubatch, n_seq_max, n_threads, n_threads_batch, pooling, flash_attn, type_k, type_v, embeddings, offload_kqv, op_offload }",
    placement: "GGML selector order stays unchanged for GPU placement; CPU uses the native host backend. Empty selection uses native defaults.",
    placement_stage: Placement::ModelLoad,
    device_selection: Selection::NativeDefaultOrHostOrOffloadSet,
    stages: "GGUF model/vocabulary and llama_context have independent handles; context retains its model. No partial weight upload API in this adapter.",
    precision: "Weights retain GGUF storage types; ContextOptions selects K/V storage types (model/device dependent).",
    sharding: "Explicit GGUF file splits; selectable GPU layer/row split, main GPU and tensor_split weights; GPU capability depends on loaded GGML devices.",
    offload_splits: &[OffloadSplit::Layer, OffloadSplit::Row],
    offload_may_fallback_to_host: false,
    load_progress: Progress::Fraction,
    load_stop: Stop::Native,
    operations: OPERATIONS,
};

pub struct Llama(&'static Runtime, crate::windows_gpu::Facts);

impl Llama {
    /// # Safety
    /// The directory must hold the trusted ABI-matched DLLs from the pinned build.
    pub unsafe fn open(directory: &Path) -> Result<Self> {
        let directory = directory.canonicalize()?;
        let _guard = NATIVE.write().unwrap();
        if let Some(runtime) = RUNTIME.get() {
            if runtime.directory != directory {
                return Err(Error::Invalid(
                    "llama.cpp runtime already uses another binary directory",
                ));
            }
            return Ok(Self(runtime, Default::default()));
        }
        let library = open_dll(&directory, "atelier-llama-llama.dll")?;
        let api = unsafe { raw::Api::from_library(library) }
            .map_err(|err| Error::native("llama.cpp C ABI", None, err.to_string()))?;
        unsafe { api.llama_log_set(Some(native_log_callback), std::ptr::null_mut()) };
        let ggml = Ggml::open(&directory, "llama")?;
        unsafe { api.llama_backend_init() };
        // GGML registration and the DLL lifetime are process-wide.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitMode {
    None,
    Layer,
    Row,
}

#[derive(Clone, Default)]
pub struct ModelOptions {
    pub n_gpu_layers: Option<i32>,
    pub split_mode: Option<SplitMode>,
    pub main_gpu: Option<i32>,
    pub tensor_split: Vec<f32>,
    pub use_mmap: Option<bool>,
    pub use_mlock: Option<bool>,
    pub check_tensors: Option<bool>,
    pub vocab_only: Option<bool>,
}

#[derive(Clone, Copy, Debug)]
pub enum KvType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

impl KvType {
    fn native(self) -> raw::ggml_type {
        match self {
            Self::F32 => raw::ggml_type_GGML_TYPE_F32,
            Self::F16 => raw::ggml_type_GGML_TYPE_F16,
            Self::Bf16 => raw::ggml_type_GGML_TYPE_BF16,
            Self::Q4_0 => raw::ggml_type_GGML_TYPE_Q4_0,
            Self::Q4_1 => raw::ggml_type_GGML_TYPE_Q4_1,
            Self::Q5_0 => raw::ggml_type_GGML_TYPE_Q5_0,
            Self::Q5_1 => raw::ggml_type_GGML_TYPE_Q5_1,
            Self::Q8_0 => raw::ggml_type_GGML_TYPE_Q8_0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Pooling {
    Unspecified,
    None,
    Mean,
    Cls,
    Last,
    Rank,
}

#[derive(Clone, Copy, Debug)]
pub enum FlashAttention {
    Auto,
    Enabled,
    Disabled,
}

#[derive(Default)]
pub struct ContextOptions {
    pub n_ctx: Option<u32>,
    pub n_batch: Option<u32>,
    pub n_ubatch: Option<u32>,
    pub n_seq_max: Option<u32>,
    pub n_threads: Option<i32>,
    pub n_threads_batch: Option<i32>,
    pub pooling: Option<Pooling>,
    pub flash_attn: Option<FlashAttention>,
    pub type_k: Option<KvType>,
    pub type_v: Option<KvType>,
    pub embeddings: Option<bool>,
    pub offload_kqv: Option<bool>,
    pub op_offload: Option<bool>,
}

impl Backend for Llama {
    fn description(&self) -> &'static Description {
        &DESCRIPTION
    }

    fn devices(&self) -> Result<Inventory> {
        let _guard = NATIVE.read().unwrap();
        self.0.ggml.devices(&self.1)
    }

    fn load_selected(
        &self,
        request: Load<'_>,
        offload: Option<GpuOffload>,
        mut control: Control<'_>,
    ) -> Result<Box<dyn Loaded>> {
        let options = options::<ModelOptions>(request.options, "expected llama::ModelOptions")?;
        if options.vocab_only == Some(true) {
            control.stop = None;
        }
        let Some(offload) = offload else {
            return self.load_native(request, options, control);
        };
        if options.vocab_only == Some(true) || options.n_gpu_layers.is_some_and(|n| n <= 0) {
            return Err(Error::Unsupported(
                "GPU placement requires llama.cpp weight offload",
            ));
        }
        let mode = match offload {
            GpuOffload::Single => SplitMode::None,
            GpuOffload::Split(OffloadSplit::Layer) => SplitMode::Layer,
            GpuOffload::Split(OffloadSplit::Row) => SplitMode::Row,
        };
        if options.split_mode.is_some_and(|native| native != mode) {
            return Err(Error::Invalid(
                "llama.cpp split_mode conflicts with scheduled placement",
            ));
        }
        if mode == SplitMode::Row {
            let _guard = NATIVE.read().unwrap();
            self.0
                .ggml
                .require_row_split(request.devices, !options.tensor_split.is_empty())?;
        }
        if mode != SplitMode::None
            && options
                .tensor_split
                .iter()
                .any(|weight| !weight.is_finite() || *weight <= 0.0)
        {
            return Err(Error::Invalid(
                "scheduled split weights must be positive and finite",
            ));
        }
        let options = ModelOptions {
            split_mode: Some(mode),
            ..options.clone()
        };
        self.load_native(request, &options, control)
    }

    fn load(&self, request: Load<'_>, control: Control<'_>) -> Result<Box<dyn Loaded>> {
        let opts = options::<ModelOptions>(request.options, "expected llama::ModelOptions")?;
        self.load_native(request, opts, control)
    }
}

impl Llama {
    fn load_native(
        &self,
        request: Load<'_>,
        opts: &ModelOptions,
        control: Control<'_>,
    ) -> Result<Box<dyn Loaded>> {
        control.before_call(
            DESCRIPTION.load_stop,
            DESCRIPTION.load_progress,
            Delivery::Single,
        )?;
        let runtime = self.0;
        let _guard = NATIVE.write().unwrap();
        let api = &runtime.api;
        let mut params = unsafe { api.llama_model_default_params() };
        let raw_devices = runtime.ggml.raw_devices()?;
        let mut device_list = Vec::new();
        let mut explicit_cpu = false;
        for id in request.devices {
            let (device, kind) = select_device(&raw_devices, id)?;
            match kind {
                DeviceKind::Cpu => explicit_cpu = true,
                DeviceKind::Gpu | DeviceKind::IntegratedGpu => device_list.push(device.cast()),
                _ => {
                    return Err(Error::Unsupported(
                        "llama.cpp explicit offload requires a GPU or iGPU",
                    ));
                }
            }
        }
        if explicit_cpu && !device_list.is_empty() {
            return Err(Error::Invalid(
                "CPU is implicit alongside llama.cpp GPU selectors",
            ));
        }
        let max_devices = unsafe { api.llama_max_devices() };
        if device_list.len() > max_devices {
            return Err(Error::Invalid("too many llama.cpp offload devices"));
        }
        let gpu_count = device_list.len();
        let cpu_only = explicit_cpu
            || (request.devices.is_empty()
                && !raw_devices
                    .iter()
                    .any(|(_, kind)| matches!(kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)));
        if !request.devices.is_empty() {
            device_list.push(ptr::null_mut());
            params.devices = device_list.as_mut_ptr();
        }
        if explicit_cpu && opts.n_gpu_layers.is_some_and(|count| count != 0) {
            return Err(Error::Invalid("CPU selection requires n_gpu_layers = 0"));
        }
        params.n_gpu_layers =
            opts.n_gpu_layers
                .unwrap_or(if explicit_cpu { 0 } else { params.n_gpu_layers });
        params.split_mode = match opts.split_mode {
            Some(SplitMode::None) => raw::llama_split_mode_LLAMA_SPLIT_MODE_NONE,
            Some(SplitMode::Layer) => raw::llama_split_mode_LLAMA_SPLIT_MODE_LAYER,
            Some(SplitMode::Row) => raw::llama_split_mode_LLAMA_SPLIT_MODE_ROW,
            None => params.split_mode,
        };
        params.main_gpu = opts.main_gpu.unwrap_or(params.main_gpu);
        if cpu_only && (opts.main_gpu.is_some() || !opts.tensor_split.is_empty()) {
            return Err(Error::Unsupported(
                "GPU split parameters require GPU devices",
            ));
        }
        let tensor_split = if opts.tensor_split.is_empty() {
            Vec::new()
        } else {
            if gpu_count == 0 || opts.tensor_split.len() != gpu_count {
                return Err(Error::Invalid(
                    "tensor_split requires one weight per explicitly selected GPU",
                ));
            }
            let mut tensor_split = opts.tensor_split.clone();
            tensor_split.resize(max_devices, 0.0);
            tensor_split
        };
        if !tensor_split.is_empty() {
            params.tensor_split = tensor_split.as_ptr();
        }
        if opts.use_mmap == Some(true) && !unsafe { api.llama_supports_mmap() } {
            return Err(Error::Unsupported("llama.cpp mmap"));
        }
        if opts.use_mlock == Some(true) && !unsafe { api.llama_supports_mlock() } {
            return Err(Error::Unsupported("llama.cpp mlock"));
        }
        params.use_mmap = opts.use_mmap.unwrap_or(params.use_mmap);
        params.use_mlock = opts.use_mlock.unwrap_or(params.use_mlock);
        params.check_tensors = opts.check_tensors.unwrap_or(params.check_tensors);
        params.vocab_only = opts.vocab_only.unwrap_or(params.vocab_only);
        if params.vocab_only {
            control.before_call(Stop::Unsupported, Progress::Unsupported, Delivery::Single)?;
        }
        let callback = Callback::new(control);
        params.progress_callback = Some(load_progress);
        params.progress_callback_user_data = ptr::from_ref(&callback).cast_mut().cast();
        let pointer = match request.artifact {
            Artifact::File(path) => unsafe {
                api.llama_model_load_from_file(native_path(path)?.as_ptr(), params)
            },
            Artifact::Files(paths) if !paths.is_empty() => {
                let paths = paths
                    .iter()
                    .map(|path| native_path(path))
                    .collect::<Result<Vec<_>>>()?;
                let mut pointers = paths.iter().map(|path| path.as_ptr()).collect::<Vec<_>>();
                unsafe {
                    api.llama_model_load_from_splits(pointers.as_mut_ptr(), pointers.len(), params)
                }
            }
            _ => return Err(Error::Unsupported("llama.cpp requires GGUF file paths")),
        };
        let model = NonNull::new(pointer).map(|pointer| Model {
            runtime,
            pointer,
            cpu_only,
            vocab_only: params.vocab_only,
        });
        // Release the loader lock before Model can be dropped on early return.
        drop(_guard);
        callback.finish()?;
        Ok(Box::new(Rc::new(model.ok_or_else(|| {
            Error::native("llama_model_load", None, "no model returned")
        })?)))
    }
}

unsafe extern "C" fn load_progress(progress: f32, data: *mut c_void) -> bool {
    let callback = unsafe { &*data.cast::<Callback<'_>>() };
    callback.emit(Event::LoadFraction(progress));
    !callback.abort()
}

struct Model {
    runtime: &'static Runtime,
    pointer: NonNull<raw::llama_model>,
    cpu_only: bool,
    vocab_only: bool,
}

impl Drop for Model {
    fn drop(&mut self) {
        let _guard = NATIVE.read().unwrap();
        unsafe { self.runtime.api.llama_model_free(self.pointer.as_ptr()) };
    }
}

impl Loaded for Rc<Model> {
    fn facts(&self) -> Result<LoadedFacts> {
        let _guard = NATIVE.read().unwrap();
        let api = &self.runtime.api;
        let model = self.pointer.as_ptr();
        let mut operations = OPERATIONS[..2].to_vec();
        if !self.vocab_only {
            if unsafe { api.llama_model_has_encoder(model) } {
                operations.push(OPERATIONS[2]);
            }
            if unsafe { api.llama_model_has_decoder(model) } {
                let mut decode = OPERATIONS[3];
                if !self.cpu_only {
                    decode.stop = Stop::Unsupported;
                }
                operations.extend([decode, OPERATIONS[4]]);
            }
        }
        Ok(LoadedFacts {
            weight_bytes: (!self.vocab_only).then(|| unsafe { api.llama_model_size(model) }),
            operations,
            ..LoadedFacts::default()
        })
    }

    fn prepare(&self, request: Prepare<'_>) -> Result<Box<dyn Execution>> {
        if !request.devices.is_empty() {
            return Err(Error::Unsupported(
                "llama.cpp placement is set at model load",
            ));
        }
        let opts = options::<ContextOptions>(request.options, "expected llama::ContextOptions")?;
        let _guard = NATIVE.read().unwrap();
        let api = &self.runtime.api;
        let mut params = unsafe { api.llama_context_default_params() };
        params.n_ctx = opts.n_ctx.unwrap_or(params.n_ctx);
        params.n_batch = opts.n_batch.unwrap_or(params.n_batch);
        params.n_ubatch = opts.n_ubatch.unwrap_or(params.n_ubatch);
        params.n_seq_max = opts.n_seq_max.unwrap_or(params.n_seq_max);
        params.n_threads = opts.n_threads.unwrap_or(params.n_threads);
        params.n_threads_batch = opts.n_threads_batch.unwrap_or(params.n_threads_batch);
        params.pooling_type = match opts.pooling {
            Some(Pooling::Unspecified) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_UNSPECIFIED,
            Some(Pooling::None) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_NONE,
            Some(Pooling::Mean) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_MEAN,
            Some(Pooling::Cls) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_CLS,
            Some(Pooling::Last) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_LAST,
            Some(Pooling::Rank) => raw::llama_pooling_type_LLAMA_POOLING_TYPE_RANK,
            None => params.pooling_type,
        };
        params.flash_attn_type = match opts.flash_attn {
            Some(FlashAttention::Auto) => raw::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_AUTO,
            Some(FlashAttention::Enabled) => {
                raw::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED
            }
            Some(FlashAttention::Disabled) => {
                raw::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_DISABLED
            }
            None => params.flash_attn_type,
        };
        params.type_k = opts.type_k.map_or(params.type_k, KvType::native);
        params.type_v = opts.type_v.map_or(params.type_v, KvType::native);
        params.embeddings = opts.embeddings.unwrap_or(params.embeddings);
        params.offload_kqv = opts.offload_kqv.unwrap_or(params.offload_kqv);
        params.op_offload = opts.op_offload.unwrap_or(params.op_offload);
        let pointer = if self.vocab_only {
            None
        } else {
            Some(
                NonNull::new(unsafe { api.llama_init_from_model(self.pointer.as_ptr(), params) })
                    .ok_or_else(|| {
                    Error::native("llama_init_from_model", None, "no context returned")
                })?,
            )
        };
        Ok(Box::new(Context {
            model: self.clone(),
            pointer,
            embeddings: params.embeddings,
        }))
    }
}

pub enum Input {
    Tokenize {
        text: Vec<u8>,
        add_special: bool,
        parse_special: bool,
    },
    TokenPiece {
        token: i32,
        lstrip: i32,
        special: bool,
    },
    Batch {
        encode: bool,
        batch: Batch,
        read: Read,
        sample: Option<Sampler>,
    },
    ClearMemory {
        data: bool,
    },
}

pub enum BatchData {
    Tokens(Vec<i32>),
    Embeddings(Vec<f32>),
}

/// Parallel fields of llama_batch. Empty optional arrays select the native defaults.
pub struct Batch {
    pub data: BatchData,
    pub positions: Vec<i32>,
    pub sequence_ids: Vec<Vec<i32>>,
    pub output: Vec<i8>,
}

pub enum Read {
    None,
    Logits(Vec<i32>),
    TokenEmbeddings(Vec<i32>),
    SequenceEmbeddings(Vec<i32>),
}

#[derive(Clone, Copy)]
pub enum Sampler {
    Greedy,
    Distribution(u32),
}

#[derive(Debug)]
pub enum Output {
    Tokens(Vec<i32>),
    Bytes(Vec<u8>),
    Batch {
        rows: Vec<Vec<f32>>,
        token: Option<(i32, bool)>,
    },
    Cleared,
}

struct Context {
    model: Rc<Model>,
    pointer: Option<NonNull<raw::llama_context>>,
    embeddings: bool,
}

impl Drop for Context {
    fn drop(&mut self) {
        let _guard = NATIVE.read().unwrap();
        if let Some(pointer) = self.pointer {
            unsafe { self.model.runtime.api.llama_free(pointer.as_ptr()) };
        }
    }
}

impl Execution for Context {
    fn operation(&self, input: &dyn Any) -> Result<&'static str> {
        Ok(match options::<Input>(input, "expected llama::Input")? {
            Input::Tokenize { .. } => "tokenize",
            Input::TokenPiece { .. } => "token_to_piece",
            Input::Batch { encode: true, .. } => "encode",
            Input::Batch { encode: false, .. } => "decode",
            Input::ClearMemory { .. } => "memory_clear",
        })
    }

    fn execute(&mut self, input: &dyn Any, control: Control<'_>) -> Result<NativeOutput> {
        let input = options::<Input>(input, "expected llama::Input")?;
        let stop = match input {
            Input::Batch { encode: false, .. } if self.model.cpu_only => Stop::NativeCpuOnly,
            _ => Stop::Unsupported,
        };
        control.before_call(stop, Progress::Unsupported, Delivery::Single)?;
        let _guard = NATIVE.read().unwrap();
        let api = &self.model.runtime.api;
        let model = self.model.pointer.as_ptr();
        let vocab = unsafe { api.llama_model_get_vocab(model) };
        let output = match input {
            Input::Tokenize {
                text,
                add_special,
                parse_special,
            } => {
                let len =
                    i32::try_from(text.len()).map_err(|_| Error::Invalid("llama text length"))?;
                let tokens = sized_output(|buffer, capacity| unsafe {
                    api.llama_tokenize(
                        vocab,
                        text.as_ptr().cast(),
                        len,
                        buffer,
                        capacity,
                        *add_special,
                        *parse_special,
                    )
                })?;
                Output::Tokens(tokens)
            }
            Input::TokenPiece {
                token,
                lstrip,
                special,
            } => {
                if *token < 0 || *token >= unsafe { api.llama_vocab_n_tokens(vocab) } {
                    return Err(Error::Invalid("llama_token outside vocabulary"));
                }
                Output::Bytes(sized_output::<u8>(|buffer, capacity| unsafe {
                    api.llama_token_to_piece(
                        vocab,
                        *token,
                        buffer.cast(),
                        capacity,
                        *lstrip,
                        *special,
                    )
                })?)
            }
            Input::ClearMemory { data } => {
                let context = self.context()?;
                let memory = unsafe { api.llama_get_memory(context) };
                if memory.is_null() {
                    return Err(Error::Unsupported("model has no llama.cpp context memory"));
                }
                unsafe { api.llama_memory_clear(memory, *data) };
                Output::Cleared
            }
            Input::Batch {
                encode,
                batch,
                read,
                sample,
            } => {
                let supported = unsafe {
                    if *encode {
                        api.llama_model_has_encoder(model)
                    } else {
                        api.llama_model_has_decoder(model)
                    }
                };
                if !supported {
                    return Err(Error::Unsupported(
                        "model does not have the requested encoder or decoder",
                    ));
                }
                if *encode && sample.is_some() {
                    return Err(Error::Unsupported("sampling requires a decode call"));
                }
                self.batch(vocab, *encode, batch, read, *sample, control)?
            }
        };
        Ok(Box::new(output))
    }
}

impl Context {
    fn context(&self) -> Result<*mut raw::llama_context> {
        self.pointer
            .map(NonNull::as_ptr)
            .ok_or(Error::Unsupported("vocabulary-only load"))
    }

    fn batch(
        &self,
        vocab: *const raw::llama_vocab,
        encode: bool,
        batch: &Batch,
        read: &Read,
        sample: Option<Sampler>,
        control: Control<'_>,
    ) -> Result<Output> {
        let context = self.context()?;
        let api = &self.model.runtime.api;
        let model = self.model.pointer.as_ptr();
        let n_vocab = unsafe { api.llama_vocab_n_tokens(vocab) };
        let n_embd = unsafe { api.llama_model_n_embd(model) } as usize;
        let (token, embedding, count) = match &batch.data {
            BatchData::Tokens(tokens) => (array_ptr(tokens), ptr::null_mut(), tokens.len()),
            BatchData::Embeddings(values) => {
                if n_embd == 0 || values.len() % n_embd != 0 {
                    return Err(Error::Invalid("llama embedding width"));
                }
                (ptr::null_mut(), array_ptr(values), values.len() / n_embd)
            }
        };
        if count == 0 || count > unsafe { api.llama_n_batch(context) } as usize {
            return Err(Error::Invalid(
                "llama batch size exceeds context limits or is empty",
            ));
        }
        for length in [
            batch.positions.len(),
            batch.sequence_ids.len(),
            batch.output.len(),
        ] {
            if length != 0 && length != count {
                return Err(Error::Invalid("llama batch field length"));
            }
        }
        let mut sequence_counts = Vec::with_capacity(batch.sequence_ids.len());
        let mut sequence_pointers = Vec::with_capacity(batch.sequence_ids.len());
        for ids in &batch.sequence_ids {
            if ids.is_empty() {
                return Err(Error::Invalid("each llama batch row needs a sequence ID"));
            }
            sequence_counts.push(
                i32::try_from(ids.len()).map_err(|_| Error::Invalid("llama sequence count"))?,
            );
            sequence_pointers.push(array_ptr(ids));
        }
        let native = raw::llama_batch {
            n_tokens: count as i32,
            token,
            embd: embedding,
            pos: array_ptr(&batch.positions),
            n_seq_id: array_ptr(&sequence_counts),
            seq_id: array_ptr(&sequence_pointers),
            logits: array_ptr(&batch.output),
        };
        let pooling = unsafe { api.llama_pooling_type(context) };
        let unpooled = pooling == raw::llama_pooling_type_LLAMA_POOLING_TYPE_NONE;
        let logits_available = !self.embeddings;
        let output_count = if batch.output.is_empty() {
            if self.embeddings || encode { count } else { 1 }
        } else {
            batch.output.iter().filter(|&&value| value != 0).count()
        };
        if sample.is_some() && (!logits_available || output_count == 0) {
            return Err(Error::Invalid("llama sampling requires output logits"));
        }
        match read {
            Read::Logits(_) if !logits_available => {
                return Err(Error::Unsupported("logits in embeddings mode"));
            }
            Read::TokenEmbeddings(_) if !self.embeddings || !unpooled => {
                return Err(Error::Unsupported("requires unpooled embeddings context"));
            }
            Read::SequenceEmbeddings(_) if !self.embeddings || unpooled => {
                return Err(Error::Unsupported("requires pooled embeddings context"));
            }
            _ => {}
        }
        let callback = Callback::new(control);
        let code = unsafe {
            if callback.control.stop.is_some() {
                api.llama_set_abort_callback(
                    context,
                    Some(decode_abort),
                    ptr::from_ref(&callback).cast_mut().cast(),
                );
            }
            let code = if encode {
                api.llama_encode(context, native)
            } else {
                api.llama_decode(context, native)
            };
            // Native work may outlive decode's return. Finish before releasing
            // borrowed batch arrays or replacing the callback userdata.
            api.llama_synchronize(context);
            if callback.control.stop.is_some() {
                api.llama_set_abort_callback(context, None, ptr::null_mut());
            }
            code
        };
        callback.finish()?;
        if code == 2 && !encode {
            return Err(Error::Stopped);
        }
        if code != 0 {
            return Err(Error::native(
                if encode {
                    "llama_encode"
                } else {
                    "llama_decode"
                },
                i64::from(code),
                "batch did not complete",
            ));
        }
        let copy_row = |pointer: *const f32, width| {
            if pointer.is_null() {
                return Err(Error::Invalid("llama requested output row is unavailable"));
            }
            // Width comes from the live model and the selected native output kind.
            Ok(unsafe { std::slice::from_raw_parts(pointer, width) }.to_vec())
        };
        let rows = match read {
            Read::None => Vec::new(),
            Read::Logits(indices) => indices
                .iter()
                .map(|&index| {
                    copy_row(
                        unsafe { api.llama_get_logits_ith(context, index) },
                        n_vocab as usize,
                    )
                })
                .collect::<Result<_>>()?,
            Read::TokenEmbeddings(indices) => indices
                .iter()
                .map(|&index| {
                    copy_row(
                        unsafe { api.llama_get_embeddings_ith(context, index) },
                        n_embd,
                    )
                })
                .collect::<Result<_>>()?,
            Read::SequenceEmbeddings(sequences) => {
                let width = if pooling == raw::llama_pooling_type_LLAMA_POOLING_TYPE_RANK {
                    (unsafe { api.llama_model_n_cls_out(model) }) as usize
                } else {
                    n_embd
                };
                sequences
                    .iter()
                    .map(|&sequence| {
                        copy_row(
                            unsafe { api.llama_get_embeddings_seq(context, sequence) },
                            width,
                        )
                    })
                    .collect::<Result<_>>()?
            }
        };
        let token = if let Some(sample) = sample {
            let sampler = unsafe {
                match sample {
                    Sampler::Greedy => api.llama_sampler_init_greedy(),
                    Sampler::Distribution(seed) => api.llama_sampler_init_dist(seed),
                }
            };
            let sampler = NonNull::new(sampler)
                .ok_or_else(|| Error::native("llama_sampler_init", None, "no sampler returned"))?;
            let token = unsafe {
                let id = api.llama_sampler_sample(sampler.as_ptr(), context, -1);
                api.llama_sampler_free(sampler.as_ptr());
                (id, api.llama_vocab_is_eog(vocab, id))
            };
            Some(token)
        } else {
            None
        };
        Ok(Output::Batch { rows, token })
    }
}

unsafe extern "C" fn decode_abort(data: *mut c_void) -> bool {
    unsafe { &*data.cast::<Callback<'_>>() }.abort()
}

fn sized_output<T: Copy + Default>(call: impl Fn(*mut T, i32) -> i32) -> Result<Vec<T>> {
    let mut output = vec![T::default(); 32];
    let mut count = call(output.as_mut_ptr(), output.len() as i32);
    if count < 0 {
        let required = count
            .checked_neg()
            .ok_or(Error::Invalid("llama output length"))?;
        output.resize(required as usize, T::default());
        count = call(output.as_mut_ptr(), required);
    }
    if count < 0 || count as usize > output.len() {
        return Err(Error::native(
            "llama vocabulary conversion",
            i64::from(count),
            "output buffer rejected",
        ));
    }
    output.truncate(count as usize);
    Ok(output)
}

// The pinned llama batch allocator only borrows these caller arrays.
// It builds its own arrays for omitted fields or overridden output flags.
fn array_ptr<T>(values: &[T]) -> *mut T {
    if values.is_empty() {
        ptr::null_mut()
    } else {
        values.as_ptr().cast_mut()
    }
}

unsafe extern "C" fn native_log_callback(
    level: raw::ggml_log_level,
    text: *const std::ffi::c_char,
    _: *mut std::ffi::c_void,
) {
    unsafe { crate::native_log::callback("llama.cpp", level, text) };
}
